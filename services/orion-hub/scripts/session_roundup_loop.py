"""Session threads: coding sessions write to Orion; Orion asks questions at each round-up (5 min).

Design: docs/superpowers/specs/2026-11-15-session-threads-design.md.
Pure rules (caps, the round-up bucket, receipt, prompt, parser, PR comment text): ``orion/session_threads/core.py``.

1. **Intake** (``SessionRoundupLoop.intake``, called by ``POST /api/session-threads/message``): a
   coding session sends a message, usually a pull request's design spec and/or code diff (an
   attachment with ``kind: "diff"``). Hub stores it as a
   ``session`` turn, stores its own receipt as a ``hub`` turn, and shows both in Hub chat. The receipt
   is Hub's, never Orion's, and says Orion has NOT read the message. No GPU.
2. **The round-up** (``tick``): every bucket (``HUB_SESSION_ROUNDUP_INTERVAL_SEC``, 5 min by default) Hub takes the held
   threads whose message arrived before the bucket started and submits durable runs
   (``session_roundup.orion_turn``), oldest threads first, each prompt holding as many threads as fit. Up to
   ``HUB_SESSION_ROUNDUP_MAX_CONCURRENT`` rounds are in flight at once (one agent GPU lease each), and each round in
   flight is polled on its own, so one slow or failed round never holds up another. Run id
   ``session-roundup-<utc bucket start>`` for a bucket's first round, ``...-r<k>`` for its k-th; an id once used
   (on a thread or a turn) is never used again. No held thread: nothing is submitted. The threads are marked
   ``reading`` BEFORE the submit, so a Hub restart finds each round by its id and resubmits that same id
   (durable-runs keeps the run it has). A ``reading`` thread is never selected, so no thread is in two rounds,
   and a thread is read at most once a bucket.
3. **Orion's reply** is cut into one section per thread by code and stored as an ``orion`` turn on
   each thread. A reply with no usable section for a thread is marked ``unparsed`` and ``requeued``:
   it is sent nowhere, it does NOT use one of the thread's question rounds, and the thread is read again
   next round-up (a parse accident is not Orion's silence). The whole reply is stored on the thread only
   in a round of one thread; in a larger round it holds other threads' sections, so it stays only on
   the round's durable run. It counts as a
   failure toward the cap below. Empty text, a cut-short turn or a failed run fails the round: the
   threads go back to ``held`` for the next round-up, and after 3 failures in a row a thread stays
   ``failed`` until a new session message re-holds it. A run the body never gave a turn in time
   (``core.is_body_refusal``: past its admission deadline before any turn, or still waiting for the
   pool 30 min after it) is not a failure: the threads are held again with their count unchanged,
   until the NEWEST unread message is ``core.BODY_REFUSAL_MAX_AGE_SEC`` old (a new message restarts
   that clock and zeroes the count). A prompt the GPU pool refuses as too big for the lane
   (``core.is_sizing_refusal``) is Hub's sizing: no strike, and Hub halves its prompt budget.
4. **The PR comment**: for a thread with a pull request and real questions Hub posts one comment on
   the PR with Orion's GitHub token, only while the PR is open. Code does it, not the model. The
   prompt tells Orion when a thread's PR is closed or merged.
6. **Delivery**: Orion's questions are shown once to each session that asks for them (sender or
   branch), and stay pending for new sessions until a session replies on the thread.
5. **At most 3 rounds of questions per thread** (``core.MAX_QUESTION_ROUNDS_PER_THREAD``): once Orion has
   used them on a thread, a session reply is still read at the next round-up, but the prompt marks the thread
   ANSWER PHASE and what Orion writes for it is stored as a closing note (status ``closed``): never a
   PR comment, never handed to a session as questions. Question-like lines in it are counted in the log.
   A draft the words check kept off the PR gives its round back, once per review number (``core.refunded_drafts``).

7. **Juniper's chat ask** ("review PR #N", ``claim_pr_review``): the same review, started now. The ask is a session
   turn marked ``core.REVIEW_REQUEST_META``; its round skips the bucket wait, the seat cap and the strike wait, reads
   that thread alone, and is urgent on the GPU pool. It counts as one of the 3 rounds, and past 3 it is still a full
   review whose questions Hub posts. Hub chat opens Orion's answer where Juniper asked.

Not the consult queue (scripts/consult_loop.py): no Claude, no weekly cap, its own workflow and act
family. Turns are NOT written to ``chat_history_log``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from orion.session_threads import core
from orion.hub.runtime_activity import get_runtime_activity
from orion.privacy.public_text import LEFT_OUT, leave_names_out, load_hashes

from orion.schemas.session_roundup_run import SESSION_ROUNDUP_TAG   # the round's harness source tag prefix

logger = logging.getLogger("orion-hub.session_threads")

MIGRATION = "services/orion-sql-db/manual_migration_orion_session_thread_v1.sql"
FRAME_KIND = "session_thread_turn"

_THREAD_COLUMNS = (
    "thread_id, source_ref, kind, title, session_id, session_name, worktree, branch, pr_number, pr_url, "
    "spec_paths, status, status_reason, last_roundup_id, roundup_failures, created_at, updated_at"
)
_TURN_COLUMNS = (
    "turn_id, seq, thread_id, speaker, body, session_id, roundup_id, delivered_at, pr_comment_url, meta, created_at"
)
# The thread's first message came from Hub's backfill (scripts/session_pr_backfill.py): its reason, else NULL.
# On thread rows so a session (and the draft gate) can see Hub, not a session, opened the thread.
_BACKFILL_SQL = ("(SELECT s.meta->>'backfill_reason' FROM orion_session_turn s WHERE s.thread_id = h.thread_id "
                 "AND s.speaker = 'session' ORDER BY s.seq LIMIT 1) AS backfill_reason")
_CUT_SHORT_RE = re.compile(r"^\s*\[cut short\b", re.IGNORECASE)
# Makes each round's data-fence lines unguessable for a session (core.fence_lines). Per process: after a
# restart a resubmitted prompt differs by its fence only, and durable-runs keeps the run it already has.
_FENCE_SECRET = secrets.token_hex(16)
# A run with no end in sight this long after its own deadline: Hub stops waiting for it.
OVERDUE_GRACE_SEC = core.RECON_OVERDUE_GRACE_SEC
# durable-runs unreachable this long: Hub logs session_roundup_durable_down (once a bucket) and status() shows it.
DURABLE_DOWN_WARN_SEC = 1800.0
# A round whose threads were released while its run had not ended (an overdue round, cancelled): counted as in
# flight (it may still hold a GPU seat) until durable-runs shows the run final, or this long at most.
# What binds what (Orion, PR #4205 r2 Q1): the run's admission deadline (bucket + run_deadline_sec) binds both the
# turn budget (orion_timeout_sec) and this cap. durable-runs clips each attempt to min(timeout_sec, deadline - now)
# and fails a run at a node boundary past it (admission_runtime.py execute / guard; tests
# test_turn_limit_sent_to_hub_is_clamped_to_the_run_deadline, test_urgent_turn_running_at_its_deadline_fails_...),
# and the pool refuses a grant past it (reason "deadline"). A drain starts only once a round is overdue, i.e.
# OVERDUE_GRACE_SEC after that deadline, so a working durable-runs has already ended the turn and freed the seat.
# The cap only bounds a broken durable-runs (worker stuck, run paused): seat counted until deadline + grace + cap.
DRAIN_MAX_SEC = 3600.0
# Ended durable-runs outages Hub remembers for the draft gate: well past its wait (24 h default; an outage that ended
# before a PR's wait began counts nothing), bounded in count.
DURABLE_OUTAGES_KEEP_SEC = 7 * 86400.0
DURABLE_OUTAGES_KEEP = 200
# Short outages add up: DURABLE_FLAP_COUNT or more ended in the last DURABLE_FLAP_WINDOW_SEC log
# session_roundup_durable_flapping (once a bucket). session_roundup_durable_down needs 30 continuous minutes, so it
# never fired for 2026-12-02's 31 outages of 0-5 min (Orion, PR #4134 r3 Q2).
DURABLE_FLAP_WINDOW_SEC = 3600.0
DURABLE_FLAP_COUNT = 3
# Only these end the drain. A run that holds no seat right now (waiting_resource, paused, retrying) is still drained
# until a cancel lands: a run whose cancel failed can be granted a seat later (Orion, PR #4205 r1 Q1). durable-runs
# reports "cancelled" as soon as it accepts a cancel (it sets the run's control and releases its hold in the same
# call, admission_runtime.control), so an accepted cancel ends the drain on the read right after it.
_FINAL_RUN_STATUSES = ("completed", "failed", "cancelled", "abandoned")
MIN_PROMPT_CHARS = 8000
# How long Juniper's chat ask waits to read a round's run before it trusts the round as it is (PR #4817 r1 Q9).
RUN_READ_FOR_ASK_SEC = 5.0
# How long one round waits for body maps, all its threads together (the round holds the loop's lock meanwhile). A cold
# map takes 75-120 s to build and is then kept half an hour, so the first thread pays and the rest are quick.
BODY_MAP_WAIT_SEC = 240.0
# The same for Juniper's chat ask: her reply waits on it. A cold map is not ready in time and that review goes without
# it, but durable-runs keeps building, and a round in the next half hour has it.
BODY_MAP_WAIT_FOR_ASK_SEC = 30.0
# Why a thread has no body map, in the words Orion's prompt carries (Orion, PR #5837 r1 Q4).
MAP_NOT_READY = "it was not ready when Hub's wait ran out"
MAP_UNREACHABLE = "durable-runs, which builds it, did not answer"
MAP_LOOKUP_FAILED = "the lookup failed in durable-runs"
MAP_OFF = "body maps are switched off in durable-runs"
MAP_NO_FILES = "GitHub's file list for it came back empty"
BUDGET_RESTORE_SEC = 86400.0
UNPARSED_REASON = "orion_reply_unparsed"
CUT_SHORT_REASON = "orion_turn_cut_short"
# Pre-motor warm-up of a round-up turn (pre-turn appraisal + thought: 60-353 s live, 2026-12-01). Only used to tell
# Orion roughly how much working time it has; the real motor budget is measured when the motor starts (#4126).
WARMUP_ALLOWANCE_SEC = 360.0
# How often the loop runs the nothing-is-lost recon (core.recon), and how far back it looks.
RECON_INTERVAL_SEC = 3600.0
RECON_LOOKBACK_HOURS = 14 * 24
# A fix turn that could not start is tried again each tick (2 min), this many times in all; then the record says why not.
PR_FIX_START_TRIES = 10
# Who "sends" a fix turn's summary on its thread. No coding session has this id.
PR_FIX_SESSION_ID = "orion-pr-fix"
# A diff attachment's header names the commit it was taken at (pr_message.diff_attachment).
_DIFF_HEAD_RE = re.compile(r"\bat head ([0-9a-f]{7,40})\b")


class IntakeRefused(ValueError):
    """A message Hub will not store. ``too_many``: a cap was hit (HTTP 429), not a bad message."""

    def __init__(self, detail: str, *, too_many: bool = False) -> None:
        super().__init__(detail)
        self.too_many = too_many


def fence_nonce(roundup_id: str) -> str:
    return hashlib.sha256(f"{_FENCE_SECRET}:{roundup_id}".encode()).hexdigest()[:12]


def message_digest(body: str, specs: Sequence[Dict[str, Any]]) -> str:
    h = hashlib.sha256(body.encode("utf-8"))
    for spec in specs:
        h.update(b"\0" + str(spec.get("path")).encode("utf-8") + b"\0" + str(spec.get("text")).encode("utf-8"))
    return h.hexdigest()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


def _json_field(row: Dict[str, Any], key: str) -> None:
    if isinstance(row.get(key), str):
        try:
            row[key] = json.loads(row[key])
        except ValueError:
            pass


def _thread(rec: Any) -> Dict[str, Any]:
    out = dict(rec)
    _json_field(out, "spec_paths")
    return out


def _turn(rec: Any) -> Dict[str, Any]:
    out = dict(rec)
    _json_field(out, "meta")
    return out


# --- store (asyncpg) ---------------------------------------------------------------------------


async def intake_precheck(pool, *, thread_id: Optional[str], source_ref: str) -> Dict[str, Any]:
    """What intake needs before it stores: how many threads Hub holds, and for the target thread (when
    it exists) its row, its unread session messages and the digest of its newest session message."""
    held = await pool.fetchrow(
        "SELECT count(*) AS n FROM orion_session_thread WHERE status IN ('held', 'reading')")
    rec = await pool.fetchrow(
        f"SELECT {_THREAD_COLUMNS} FROM orion_session_thread WHERE thread_id = $1::text OR "
        "($1::text IS NULL AND source_ref = $2)", thread_id, source_ref)
    out: Dict[str, Any] = {"held_threads": int(held["n"]) if held else 0, "thread": _thread(rec) if rec else None,
                           "unread": 0, "last_digest": None, "answer_phase": False}
    if rec is not None:
        orion = await pool.fetch(
            "SELECT speaker, roundup_id, pr_comment_url, meta FROM orion_session_turn WHERE thread_id = $1 "
            "AND speaker = 'orion' ORDER BY seq",
            rec["thread_id"])
        out["answer_phase"] = core.in_answer_phase([_turn(r) for r in orion])
        row = await pool.fetchrow(
            "SELECT (SELECT count(*) FROM orion_session_turn t WHERE t.thread_id = $1 AND t.speaker = 'session' "
            "AND t.roundup_id IS NULL) AS unread, (SELECT t.meta->>'digest' FROM orion_session_turn t "
            "WHERE t.thread_id = $1 AND t.speaker = 'session' ORDER BY t.seq DESC LIMIT 1) AS last_digest",
            rec["thread_id"])
        out.update(unread=int(row["unread"]), last_digest=row["last_digest"])
    return out


async def add_message(pool, *, thread_id: Optional[str], source_ref: str, kind: str, title: str, session_id: str,
                      session_name: Optional[str], worktree: Optional[str], branch: Optional[str],
                      pr_number: Optional[int], pr_url: Optional[str], spec_paths: List[str], body: str,
                      meta: Dict[str, Any], receipt: Callable[[str], str],
                      create_only: bool = False) -> Optional[Dict[str, Any]]:
    """One session message and Hub's receipt for it, in one transaction.

    ``create_only`` (Hub's backfill): only a NEW thread; None when ``source_ref`` already has one (a hook
    or a hand send got there first), so an existing thread is never re-held or re-owned.

    ``thread_id`` given: a turn on that thread (None when it does not exist). Otherwise the thread
    for ``source_ref``, created when new. The thread goes back to ``held`` (a thread in a submitted
    round stays ``reading``; the new turn waits for the next round) and its failure count resets."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            if thread_id:
                rec = await conn.fetchrow(
                    "UPDATE orion_session_thread SET status = CASE WHEN status = 'reading' THEN 'reading' ELSE 'held' END, "
                    "status_reason = NULL, roundup_failures = 0, updated_at = now() WHERE thread_id = $1 "
                    f"RETURNING {_THREAD_COLUMNS}", thread_id)
                if rec is None:
                    return None
            else:
                rec = await conn.fetchrow(
                    "INSERT INTO orion_session_thread (thread_id, source_ref, kind, title, session_id, session_name, "
                    "worktree, branch, pr_number, pr_url, spec_paths) "
                    "VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11::jsonb) "
                    + ("ON CONFLICT (source_ref) DO NOTHING " if create_only else
                    "ON CONFLICT (source_ref) DO UPDATE SET title = EXCLUDED.title, session_id = EXCLUDED.session_id, "
                    "session_name = EXCLUDED.session_name, worktree = EXCLUDED.worktree, branch = EXCLUDED.branch, "
                    "pr_url = EXCLUDED.pr_url, spec_paths = EXCLUDED.spec_paths, "
                    "status = CASE WHEN orion_session_thread.status = 'reading' THEN 'reading' ELSE 'held' END, "
                    "status_reason = NULL, roundup_failures = 0, updated_at = now() ")
                    + f"RETURNING {_THREAD_COLUMNS}",
                    _new_id(), source_ref, kind, title, session_id, session_name, worktree, branch, pr_number,
                    pr_url, json.dumps(spec_paths))
                if rec is None:   # create_only and the thread exists: nothing written
                    return None
            thread = _thread(rec)
            turn = _turn(await conn.fetchrow(
                "INSERT INTO orion_session_turn (turn_id, thread_id, speaker, body, session_id, meta, created_at) "
                f"VALUES ($1, $2, 'session', $3, $4, $5::jsonb, clock_timestamp()) RETURNING {_TURN_COLUMNS}",
                _new_id(), thread["thread_id"], body, session_id, json.dumps(meta)))
            hub = _turn(await conn.fetchrow(
                "INSERT INTO orion_session_turn (turn_id, thread_id, speaker, body, meta, created_at) "
                f"VALUES ($1, $2, 'hub', $3, $4::jsonb, clock_timestamp()) RETURNING {_TURN_COLUMNS}",
                _new_id(), thread["thread_id"], receipt(thread["thread_id"]), json.dumps({"receipt": True})))
    return {"thread": thread, "turn": turn, "receipt": hub}


async def recent_threads(pool, *, hours: float, limit: int = 100) -> List[Dict[str, Any]]:
    rows = await pool.fetch(
        f"SELECT {_THREAD_COLUMNS}, (SELECT count(*) FROM orion_session_turn t WHERE t.thread_id = h.thread_id) AS turns, "
        f"{_BACKFILL_SQL} FROM orion_session_thread h WHERE updated_at >= $1 ORDER BY updated_at DESC LIMIT $2",
        _now() - timedelta(hours=float(hours)), limit)
    return [_thread(r) for r in rows]


async def threads_for_pr(pool, pr_number: int) -> List[Dict[str, Any]]:
    """The thread of one pull request (``source_ref`` ``pr:<n>`` is unique, so at most one)."""
    rows = await pool.fetch(
        f"SELECT {_THREAD_COLUMNS}, (SELECT count(*) FROM orion_session_turn t WHERE t.thread_id = h.thread_id) AS turns, "
        f"{_BACKFILL_SQL} FROM orion_session_thread h WHERE source_ref = $1", f"pr:{int(pr_number)}")
    return [_thread(r) for r in rows]


async def pr_numbers_with_threads(pool, pr_numbers: Sequence[int]) -> set:
    """The pull request numbers among ``pr_numbers`` that already have a thread (the backfill skips them)."""
    if not pr_numbers:
        return set()
    rows = await pool.fetch("SELECT pr_number FROM orion_session_thread WHERE source_ref = ANY($1::text[])",
                            [f"pr:{int(n)}" for n in pr_numbers])
    return {int(r["pr_number"]) for r in rows if r["pr_number"] is not None}


async def get_thread(pool, thread_id: str) -> Optional[Dict[str, Any]]:
    rec = await pool.fetchrow(f"SELECT {_THREAD_COLUMNS} FROM orion_session_thread WHERE thread_id = $1", thread_id)
    return _thread(rec) if rec else None


async def thread_turns(pool, thread_ids: Sequence[str]) -> List[Dict[str, Any]]:
    rows = await pool.fetch(
        f"SELECT {_TURN_COLUMNS} FROM orion_session_turn WHERE thread_id = ANY($1::text[]) ORDER BY seq",
        list(thread_ids))
    return [_turn(r) for r in rows]


def _waits_after_strike(thread: Dict[str, Any], now: datetime) -> bool:
    """True while a thread with a strike is inside core.STRUCK_THREAD_RETRY_SEC of its struck round's bucket start
    (the round is the thread's last_roundup_id: a strike keeps it)."""
    from orion.schemas.session_roundup_run import session_roundup_bucket

    at = session_roundup_bucket(thread.get("last_roundup_id") or "")
    if not int(thread.get("roundup_failures") or 0) or at is None:
        return False
    return (now - at).total_seconds() < core.STRUCK_THREAD_RETRY_SEC


async def threads_with_status(pool, status: str) -> List[Dict[str, Any]]:
    rows = await pool.fetch(
        f"SELECT {_THREAD_COLUMNS} FROM orion_session_thread WHERE status = $1 ORDER BY updated_at, thread_id", status)
    return [_thread(r) for r in rows]


async def roundup_exists(pool, roundup_id: str) -> bool:
    """A round-up id already used: on a thread (the round in flight, or its last round), or on a turn (a round whose
    threads have moved on keeps its id on Orion's and Hub's turns). An id once used is never used again: its durable
    run exists, and a 409 would adopt that old run for new threads."""
    rec = await pool.fetchrow(
        "SELECT 1 AS x FROM orion_session_thread WHERE last_roundup_id = $1 "
        "UNION ALL SELECT 1 AS x FROM orion_session_turn WHERE roundup_id = $1 LIMIT 1", roundup_id)
    return rec is not None


async def mark_round(pool, roundup_id: str, thread_ids: Sequence[str], turn_ids: Sequence[str]) -> None:
    """The threads and session turns of one round. Written BEFORE the run is submitted."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(
                "UPDATE orion_session_thread SET status = 'reading', last_roundup_id = $1, updated_at = now() "
                "WHERE thread_id = ANY($2::text[]) AND status = 'held'", roundup_id, list(thread_ids))
            await conn.execute(
                "UPDATE orion_session_turn SET roundup_id = $1 WHERE turn_id = ANY($2::text[]) AND roundup_id IS NULL",
                roundup_id, list(turn_ids))


async def release_threads(pool, roundup_id: str, thread_ids: Sequence[str]) -> None:
    """Threads marked for a round whose prompt cannot hold them after all: held again, untouched."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(
                "UPDATE orion_session_turn SET roundup_id = NULL WHERE roundup_id = $1 AND speaker = 'session' "
                "AND thread_id = ANY($2::text[])", roundup_id, list(thread_ids))
            await conn.execute(
                "UPDATE orion_session_thread SET status = 'held', last_roundup_id = NULL, updated_at = now() "
                "WHERE thread_id = ANY($2::text[]) AND last_roundup_id = $1 AND status = 'reading'",
                roundup_id, list(thread_ids))


def _with_stale_diff_note(thread, new, earlier, shown, old, number, err: str):
    """This round's copy of a thread whose diff Hub could not refresh from GitHub: the attached diff stays, with a Hub
    line on top saying so, so Orion never reads a possibly old diff as the pull request's head (Orion, PR #4134 r2
    Q7). The stored turn is untouched."""
    note = (f"[Hub could not read pull request #{int(number)} from GitHub at round time ({core.one_line(err, 160)}). "
            "This is the diff attached earlier; the branch may have moved since. A spec file below that names a "
            "commit was read at the head: where the two differ, the spec is the newer one. Read the current code with "
            f"`gh pr diff {int(number)}` before asking about it, and say so in your answer if that read fails too.]\n")
    stale = {**old, "text": note + str(old.get("text") or "")}
    specs = [stale if s is old else s for s in shown["meta"]["spec"]]
    swap = {**shown, "meta": {**shown["meta"], "spec": specs}}
    return thread, [swap if t is shown else t for t in new], [swap if t is shown else t for t in earlier]


def _with_stale_spec_note(thread, new, earlier, shown, number, err: str):
    """Keep the attached spec files, marked as possibly old."""
    specs = []
    for spec in ((shown or {}).get("meta") or {}).get("spec") or []:
        if spec.get("kind") == core.ATTACHMENT_DIFF:
            specs.append(spec)
        else:
            specs.append({**spec, "stale": True})
    swap = {**shown, "meta": {**shown["meta"], "spec": specs}}
    return thread, [swap if t is shown else t for t in new], [swap if t is shown else t for t in earlier]


def _all_with_stale_spec_note(cands, err: str):
    out = []
    for thread, new, earlier in cands:
        shown = _shown_spec_turn(thread, new, earlier) if thread.get("pr_number") else None
        specs = [s for s in ((shown or {}).get("meta") or {}).get("spec") or []
                 if s.get("kind") != core.ATTACHMENT_DIFF]
        if shown is None or not specs or thread.get("pr_state") == "closed":
            out.append((thread, new, earlier))
            continue
        out.append(_with_stale_spec_note(thread, new, earlier, shown, thread.get("pr_number"), err))
    return out


def _all_with_stale_diff_note(cands, err: str):
    """``_with_stale_diff_note`` for every PR thread of the round that has a diff attached (the whole refresh failed)."""
    out = []
    for thread, new, earlier in cands:
        shown = _shown_spec_turn(thread, new, earlier) if thread.get("pr_number") else None
        old = next((s for s in ((shown or {}).get("meta") or {}).get("spec") or []
                    if s.get("kind") == core.ATTACHMENT_DIFF), None)
        if shown is None or old is None or thread.get("pr_state") == "closed":
            out.append((thread, new, earlier))
            continue
        out.append(_with_stale_diff_note(thread, new, earlier, shown, old, thread["pr_number"], err))
    return out


def _diff_heads(cands) -> Dict[str, Dict[str, Any]]:
    """thread_id -> {"pr": number, "head": the commit this round's diff of that PR names in its header ("at head X"),
    or None when the header names none}, for every PR thread of the round. The head Orion read, so a carried note
    and an answer both say which code they were about (Orion, #4141 r2 Q1 and Q7). Threads with no PR are left out."""
    out: Dict[str, Dict[str, Any]] = {}
    for thread, new, earlier in cands:
        number = thread.get("pr_number")
        if not number:
            continue
        shown = _shown_spec_turn(thread, new, earlier)
        diff = next((s for s in ((shown or {}).get("meta") or {}).get("spec") or []
                     if s.get("kind") == core.ATTACHMENT_DIFF), None)
        # The header line, after any one-line Hub note put on top of it.
        top = "\n".join(str((diff or {}).get("text") or "").split("\n", 3)[:3])
        found = _DIFF_HEAD_RE.search(top)
        head = found.group(1) if found else None
        if diff is None:
            # Spec files only: the commit this round's refresh read them at. A file marked stale names none.
            head = next((str(s["head_sha"])[:12] for s in ((shown or {}).get("meta") or {}).get("spec") or []
                         if s.get("head_sha") and not s.get("stale")), None)
        out[thread["thread_id"]] = {"pr": int(number), "head": head}
    return out


def _run_correlation_id(roundup_id: str) -> str:
    """The round's durable run correlation id. In gpu_pool_events.turn_correlation_id it names only the run's own
    GPU hold (holder durable-runs:<roundup id>), never the turn's model calls: those carry the turn's id
    (turn_correlation_id in the record below), which is fresh per attempt."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"orion:session_roundup:{roundup_id}"))


async def store_answer(pool, *, thread_id: str, roundup_id: str, body: str, meta: Dict[str, Any],
                       status: str, turn_id: Optional[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any], bool]:
    """Orion's turn for one thread of a round, once. Returns (thread, turn, created). The thread
    ends ``status``, or ``held`` when a session message arrived while Orion was reading.

    ``turn_id``: when this answer also owns a ``body_change_review_event`` row, that row's primary key.
    A second apply of the same round keeps the turn already stored.
    """
    async with pool.acquire() as conn:
        async with conn.transaction():
            rec = await conn.fetchrow(
                f"SELECT {_TURN_COLUMNS} FROM orion_session_turn WHERE thread_id = $1 AND roundup_id = $2 "
                "AND speaker = 'orion' LIMIT 1", thread_id, roundup_id)
            created = rec is None
            if created:
                rec = await conn.fetchrow(
                    "INSERT INTO orion_session_turn (turn_id, thread_id, speaker, body, roundup_id, meta, created_at) "
                    f"VALUES ($1, $2, 'orion', $3, $4, $5::jsonb, clock_timestamp()) RETURNING {_TURN_COLUMNS}",
                    turn_id or _new_id(), thread_id, body, roundup_id, json.dumps(meta))
            thread = await conn.fetchrow(
                "UPDATE orion_session_thread SET status = CASE WHEN EXISTS (SELECT 1 FROM orion_session_turn t "
                "WHERE t.thread_id = $1 AND t.speaker = 'session' AND t.roundup_id IS NULL) THEN 'held' ELSE $2 END, "
                "status_reason = NULL, roundup_failures = 0, updated_at = now() "
                f"WHERE thread_id = $1 AND status = 'reading' AND last_roundup_id = $3 RETURNING {_THREAD_COLUMNS}",
                thread_id, status, roundup_id)
            if thread is None:
                thread = await conn.fetchrow(
                    f"SELECT {_THREAD_COLUMNS} FROM orion_session_thread WHERE thread_id = $1", thread_id)
    return _thread(thread), _turn(rec), created


def _jsonb_param(value: Any) -> Optional[str]:
    """A jsonb parameter. None stays SQL NULL (a preview that failed). A list or dict is JSON text."""
    if value is None:
        return None
    return json.dumps(value)


_LOAD_REVIEW_BRIEF = """
SELECT turn_id, pr_number, thread_id, roundup_id, status, mapped_head_sha,
       prompt_body_map, prompt_organ_ids, prompt_files, atlas_unavailable, fence_json, reason
FROM body_change_review_event
WHERE roundup_id = $1 AND thread_id = $2
ORDER BY CASE WHEN status = 'pending' THEN 0 ELSE 1 END, created_at DESC
LIMIT 1
"""

_UPSERT_REVIEW_BRIEF = """
INSERT INTO body_change_review_event (
    turn_id, pr_number, thread_id, roundup_id, status,
    mapped_head_sha, prompt_body_map, prompt_organ_ids, prompt_files,
    atlas_unavailable, fence_json, reason,
    round_index, correlation_id, occurred_at
) VALUES (
    $1, $2, $3, $4, 'pending',
    $5, $6::jsonb, $7::jsonb, $8::jsonb,
    $9, $10::jsonb, $11,
    $12, $13, $14
)
ON CONFLICT (turn_id) DO UPDATE SET
    pr_number = EXCLUDED.pr_number,
    thread_id = EXCLUDED.thread_id,
    roundup_id = EXCLUDED.roundup_id,
    mapped_head_sha = EXCLUDED.mapped_head_sha,
    prompt_body_map = EXCLUDED.prompt_body_map,
    prompt_organ_ids = EXCLUDED.prompt_organ_ids,
    prompt_files = EXCLUDED.prompt_files,
    atlas_unavailable = EXCLUDED.atlas_unavailable,
    fence_json = CASE WHEN $15::boolean THEN EXCLUDED.fence_json
                      ELSE body_change_review_event.fence_json END,
    reason = CASE WHEN $16::boolean THEN EXCLUDED.reason
                  ELSE body_change_review_event.reason END,
    round_index = CASE WHEN $15::boolean THEN EXCLUDED.round_index
                       ELSE body_change_review_event.round_index END,
    correlation_id = CASE WHEN $15::boolean THEN EXCLUDED.correlation_id
                          ELSE body_change_review_event.correlation_id END,
    occurred_at = CASE WHEN $15::boolean THEN EXCLUDED.occurred_at
                       ELSE body_change_review_event.occurred_at END,
    updated_at = now()
WHERE body_change_review_event.status = 'pending'
"""

_DROP_OTHER_PENDING_REVIEW_BRIEF = """
DELETE FROM body_change_review_event
WHERE roundup_id = $1 AND thread_id = $2 AND status = 'pending' AND turn_id <> $3
"""

_FAIL_PENDING_REVIEW_BRIEF = """
UPDATE body_change_review_event
SET status = 'failed', reason = $3, updated_at = now()
WHERE roundup_id = $1 AND thread_id = $2 AND status = 'pending'
"""

_PRIOR_REVIEW_REASON = """
SELECT reason FROM body_change_review_event
WHERE thread_id = $1 AND roundup_id IS DISTINCT FROM $2
  AND reason IS NOT NULL AND btrim(reason) <> ''
ORDER BY created_at DESC
LIMIT 1
"""


async def load_review_brief(pool, roundup_id: str, thread_id: str) -> Optional[Dict[str, Any]]:
    """The brief row for this round and thread, pending first. None when Hub has not stored one."""
    async with pool.acquire() as conn:
        rec = await conn.fetchrow(_LOAD_REVIEW_BRIEF, roundup_id, thread_id)
    if rec is None:
        return None
    row = dict(rec)
    for key in ("prompt_body_map", "prompt_organ_ids", "prompt_files", "fence_json"):
        _json_field(row, key)
    return row


async def upsert_review_brief_pending(
    pool, *, turn_id: str, pr_number: int, thread_id: str, roundup_id: str,
    mapped_head_sha: Optional[str], prompt_body_map: Any, prompt_organ_ids: Any,
    prompt_files: Any = None, atlas_unavailable: bool = False,
    fence_json: Any = None, reason: Optional[str] = None,
    round_index: Optional[int] = None, correlation_id: Optional[str] = None,
    occurred_at: Optional[datetime] = None, update_fence: bool = False,
    update_reason: bool = False,
) -> None:
    """Insert the pending row, or refresh it while it is still pending.

    ``update_fence`` false (prompt time): the map columns move, the fence stays as it was.
    ``update_fence`` true (after a parsed answer): ``fence_json`` is stored, including SQL NULL when
    the turn had no valid fence (a code-only brief). ``update_reason`` stores ``reason`` (a fence
    that did not parse). A row already ``written`` is left alone. Any other pending row for this
    round and thread is deleted, so a second turn id does not leave an orphan.
    """
    stored_reason = str(reason)[:500] if reason else None
    async with pool.acquire() as conn:
        await conn.execute(
            _UPSERT_REVIEW_BRIEF, turn_id, int(pr_number), thread_id, roundup_id,
            mapped_head_sha, _jsonb_param(prompt_body_map), _jsonb_param(prompt_organ_ids),
            _jsonb_param(prompt_files), bool(atlas_unavailable),
            _jsonb_param(fence_json), stored_reason,
            round_index, correlation_id, occurred_at, bool(update_fence), bool(update_reason),
        )
        await conn.execute(_DROP_OTHER_PENDING_REVIEW_BRIEF, roundup_id, thread_id, turn_id)


async def load_prior_review_reason(pool, thread_id: str, roundup_id: str) -> Optional[str]:
    """The newest fence or brief failure on this thread from another round. None when there is none."""
    async with pool.acquire() as conn:
        rec = await conn.fetchrow(_PRIOR_REVIEW_REASON, thread_id, roundup_id)
    if rec is None or not str(rec["reason"] or "").strip():
        return None
    return str(rec["reason"])[:300]


async def fail_pending_review_brief(pool, roundup_id: str, thread_id: str, reason: str) -> None:
    """Keep a pending row as failed, with ``reason``, instead of deleting it."""
    async with pool.acquire() as conn:
        await conn.execute(_FAIL_PENDING_REVIEW_BRIEF, roundup_id, thread_id, str(reason or "")[:500])


async def drop_pending_review_brief(pool, roundup_id: str, thread_id: Optional[str] = None) -> None:
    """Delete pending rows for a round that will not become a brief (unparsed, failed, or not in the prompt)."""
    async with pool.acquire() as conn:
        if thread_id is None:
            await conn.execute(
                "DELETE FROM body_change_review_event WHERE roundup_id = $1 AND status = 'pending'",
                roundup_id)
        else:
            await conn.execute(
                "DELETE FROM body_change_review_event WHERE roundup_id = $1 AND thread_id = $2 "
                "AND status = 'pending'",
                roundup_id, thread_id)


async def fail_round(pool, roundup_id: str, *, reason: str, text_for: Callable[[int], str],
                     strike: bool = True, refusal_text_for: Optional[Callable[[int], str]] = None,
                     meta_extra: Optional[Dict[str, Any]] = None, open_in_chat_threads: Optional[set] = None
                     ) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """A failed round: its session turns are unread again, and each thread gets a Hub line that says so.

    ``strike`` (the round's own failure): the thread counts one failure; under the cap it is ``held``
    again, at the cap it stays ``failed``. Not a strike (the body never ran it, ``core.is_body_refusal``; or durable-runs
    dropped it, ``core.is_outage_failure``):
    ``held`` again, count unchanged. A thread whose previous round was ALSO a body refusal (its
    ``status_reason`` is one; a message or an answer clears it) gets no second Hub line: a hot week
    retries quietly instead of filling every chat window. ``text_for`` writes a strike's line,
    ``refusal_text_for`` (default ``text_for``) a body refusal's. ``meta_extra`` goes on every Hub line (a
    cut-short round's ``carry_run_id``: the pointer the threads' next round continues from); a line that
    carries it is always written. Returns (thread, Hub turn) per line."""
    out: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    async with pool.acquire() as conn:
        async with conn.transaction():
            # A body refusal on a thread whose NEWEST message of this round is older than the backstop
            # counts after all (``core.BODY_REFUSAL_MAX_AGE_SEC``): ``o.n`` is the strike per thread. The
            # newest, not the oldest: a fresh session message restarts the age clock (and ``add_message``
            # zeroes the strike count), so a thread a session still writes on is never ended by the body's
            # heat. Read before the round's turns are released below (the age is taken from them).
            rows = await conn.fetch(
                "UPDATE orion_session_thread h SET roundup_failures = h.roundup_failures + o.n, "
                "status = CASE WHEN h.roundup_failures + o.n >= $2 THEN 'failed' ELSE 'held' END, status_reason = $3, "
                "updated_at = now() FROM (SELECT x.thread_id, x.status_reason, CASE WHEN $4::int = 1 OR "
                "(SELECT max(s.created_at) FROM orion_session_turn s WHERE s.thread_id = x.thread_id "
                "AND s.roundup_id = $1 AND s.speaker = 'session') < now() - make_interval(secs => $5::float8) "
                "THEN 1 ELSE 0 END AS n FROM orion_session_thread x "
                "WHERE x.last_roundup_id = $1 AND x.status = 'reading' FOR UPDATE OF x) o "
                f"WHERE h.thread_id = o.thread_id RETURNING {', '.join('h.' + c.strip() for c in _THREAD_COLUMNS.split(','))}, "
                "o.status_reason AS prior_reason, o.n AS strike",
                roundup_id, core.MAX_CONSECUTIVE_FAILURES, reason[:300], 1 if strike else 0,
                float(core.BODY_REFUSAL_MAX_AGE_SEC))
            await conn.execute(
                "UPDATE orion_session_turn SET roundup_id = NULL WHERE roundup_id = $1 AND speaker = 'session'",
                roundup_id)
            for rec in rows:
                thread = _thread(rec)
                prior = thread.pop("prior_reason", None)
                struck = bool(thread.pop("strike", 1))
                # A thread Juniper asked about in chat always gets its line, opened where she asked (Orion, PR #4815 r1
                # Q4); only that thread: a round cancelled for her ask holds other PRs too (PR #4817 r1 Q3).
                asked = thread["thread_id"] in (open_in_chat_threads or ())
                if not struck and core.is_quiet_retry(prior or "") and not meta_extra and not asked:
                    continue
                turn = await conn.fetchrow(
                    "INSERT INTO orion_session_turn (turn_id, thread_id, speaker, body, roundup_id, meta, created_at) "
                    f"VALUES ($1, $2, 'hub', $3, $4, $5::jsonb, clock_timestamp()) RETURNING {_TURN_COLUMNS}",
                    _new_id(), thread["thread_id"],
                    (text_for if struck else (refusal_text_for or text_for))(int(thread["roundup_failures"])), roundup_id,
                    json.dumps({"roundup_failed": True, "reason": reason[:300], **(meta_extra or {}),
                                **({core.OPEN_IN_CHAT_META: True} if asked else {}),
                                **({} if struck or meta_extra else {"body_refusal": True})}))
                out.append((thread, _turn(turn)))
    return out


async def requeue_judgment_missing(pool, *, thread_id: str, roundup_id: str, body: str, meta: Dict[str, Any],
                                  text: str
                                  ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[Dict[str, Any]], bool]:
    """A first review that lacked a judgment heading: keep Orion's words, send them nowhere, read again.

    Own count (``meta.judgment_missing``). Does not add to ``roundup_failures``; sets that count back
    to 0, because the run finished. Once per (thread, round)."""
    meta = {**meta, core.JUDGMENT_MISSING_META: True, "requeued": True}
    async with pool.acquire() as conn:
        async with conn.transaction():
            rec = await conn.fetchrow(
                f"SELECT {_TURN_COLUMNS} FROM orion_session_turn WHERE thread_id = $1 AND roundup_id = $2 "
                "AND speaker = 'orion' LIMIT 1", thread_id, roundup_id)
            created = rec is None
            if created:
                rec = await conn.fetchrow(
                    "INSERT INTO orion_session_turn (turn_id, thread_id, speaker, body, roundup_id, meta, created_at) "
                    f"VALUES ($1, $2, 'orion', $3, $4, $5::jsonb, clock_timestamp()) RETURNING {_TURN_COLUMNS}",
                    _new_id(), thread_id, body, roundup_id, json.dumps(meta))
            thread = await conn.fetchrow(
                "UPDATE orion_session_thread SET roundup_failures = 0, status = 'held', status_reason = NULL, "
                f"updated_at = now() WHERE thread_id = $1 AND status = 'reading' AND last_roundup_id = $2 "
                f"RETURNING {_THREAD_COLUMNS}",
                thread_id, roundup_id)
            hub = None
            if thread is None:
                thread = await conn.fetchrow(
                    f"SELECT {_THREAD_COLUMNS} FROM orion_session_thread WHERE thread_id = $1", thread_id)
            else:
                await conn.execute(
                    "UPDATE orion_session_turn SET roundup_id = NULL WHERE roundup_id = $1 AND thread_id = $2 "
                    "AND speaker = 'session'", roundup_id, thread_id)
                hub = _turn(await conn.fetchrow(
                    "INSERT INTO orion_session_turn (turn_id, thread_id, speaker, body, roundup_id, meta, created_at) "
                    f"VALUES ($1, $2, 'hub', $3, $4, $5::jsonb, clock_timestamp()) RETURNING {_TURN_COLUMNS}",
                    _new_id(), thread_id, text, roundup_id,
                    json.dumps({core.JUDGMENT_MISSING_META: True})))
    return _thread(thread), (_turn(rec) if rec is not None else None), hub, created


async def requeue_unparsed(pool, *, thread_id: str, roundup_id: str, body: Optional[str], meta: Dict[str, Any],
                           reason: str, text_for: Callable[[int], str]
                           ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[Dict[str, Any]], bool]:
    """A thread of the round whose reply Hub could not cut: Orion's whole reply is kept as an
    ``orion`` turn (``meta.requeued``: never handed to a session, never a question round), the
    thread's session turns of this round are unread again, and the thread counts one failure (held
    under the cap, ``failed`` at it) with a Hub line. Once per (thread, round). ``body`` None: no
    Orion turn is stored (the reply holds other threads' sections; it stays on the durable run).
    Returns (thread, Orion turn or None, Hub turn or None, Orion turn created)."""
    meta = {**meta, "unparsed": True, "requeued": True}
    async with pool.acquire() as conn:
        async with conn.transaction():
            rec = await conn.fetchrow(
                f"SELECT {_TURN_COLUMNS} FROM orion_session_turn WHERE thread_id = $1 AND roundup_id = $2 "
                "AND speaker = 'orion' LIMIT 1", thread_id, roundup_id)
            created = rec is None and body is not None
            if created:
                rec = await conn.fetchrow(
                    "INSERT INTO orion_session_turn (turn_id, thread_id, speaker, body, roundup_id, meta, created_at) "
                    f"VALUES ($1, $2, 'orion', $3, $4, $5::jsonb, clock_timestamp()) RETURNING {_TURN_COLUMNS}",
                    _new_id(), thread_id, body, roundup_id, json.dumps(meta))
            thread = await conn.fetchrow(
                "UPDATE orion_session_thread SET roundup_failures = roundup_failures + 1, "
                "status = CASE WHEN roundup_failures + 1 >= $3 THEN 'failed' ELSE 'held' END, status_reason = $4, "
                f"updated_at = now() WHERE thread_id = $1 AND status = 'reading' AND last_roundup_id = $2 "
                f"RETURNING {_THREAD_COLUMNS}",
                thread_id, roundup_id, core.MAX_CONSECUTIVE_FAILURES, reason[:300])
            hub = None
            if thread is None:   # already applied (or the thread left the round): nothing more to do
                thread = await conn.fetchrow(
                    f"SELECT {_THREAD_COLUMNS} FROM orion_session_thread WHERE thread_id = $1", thread_id)
            else:
                await conn.execute(
                    "UPDATE orion_session_turn SET roundup_id = NULL WHERE roundup_id = $1 AND thread_id = $2 "
                    "AND speaker = 'session'", roundup_id, thread_id)
                hub = _turn(await conn.fetchrow(
                    "INSERT INTO orion_session_turn (turn_id, thread_id, speaker, body, roundup_id, meta, created_at) "
                    f"VALUES ($1, $2, 'hub', $3, $4, $5::jsonb, clock_timestamp()) RETURNING {_TURN_COLUMNS}",
                    _new_id(), thread_id, text_for(int(thread["roundup_failures"])), roundup_id,
                    json.dumps({"reply_unparsed": True, "reason": reason[:300],
                                **({} if body is not None else {"reply_not_stored": True})})))
    return _thread(thread), (_turn(rec) if rec is not None else None), hub, created


async def add_hub_line(pool, *, thread_id: str, body: str, meta: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """One Hub line on a thread (the recon's overdue alert). Hub's words, never Orion's. Returns (thread, turn)."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            turn = await conn.fetchrow(
                "INSERT INTO orion_session_turn (turn_id, thread_id, speaker, body, meta, created_at) "
                f"VALUES ($1, $2, 'hub', $3, $4::jsonb, clock_timestamp()) RETURNING {_TURN_COLUMNS}",
                _new_id(), thread_id, body, json.dumps(meta))
            thread = await conn.fetchrow(f"SELECT {_THREAD_COLUMNS} FROM orion_session_thread WHERE thread_id = $1",
                                         thread_id)
    return _thread(thread), _turn(turn)


async def set_post_merge_issue_url(pool, turn_id: str, url: str) -> None:
    """The findings issue of a merged PR's post-merge check, kept in the turn's meta (``pr_comment_url`` holds
    only a real comment on a pull request)."""
    await pool.execute(
        "UPDATE orion_session_turn SET meta = jsonb_set(COALESCE(meta, '{}'::jsonb), '{post_merge_issue_url}', "
        "to_jsonb($2::text)) WHERE turn_id = $1", turn_id, url)


async def set_public_receipt(pool, turn_id: str, receipt: Dict[str, Any]) -> None:
    """What became of this turn's public copy when it was not simply posted whole, in the turn's meta
    (``public_receipt``), where Orion and the Hub page can read it: ``not_posted`` (the privacy check, a pull request
    that had closed, no token, a GitHub error), ``maybe_posted`` (GitHub gave no usable answer) or
    ``lines_left_out``. Never a name, only counts and reasons."""
    await pool.execute(
        "UPDATE orion_session_turn SET meta = jsonb_set(COALESCE(meta, '{}'::jsonb), '{public_receipt}', $2::jsonb) "
        "WHERE turn_id = $1", turn_id, json.dumps(receipt))


async def set_pr_fix(pool, turn_id: str, record: Dict[str, Any]) -> None:
    """What became of the fix turn that follows this review (``meta.orion_pr_fix``): the newest record only."""
    await pool.execute(
        "UPDATE orion_session_turn SET meta = jsonb_set(COALESCE(meta, '{}'::jsonb), '{orion_pr_fix}', $2::jsonb) "
        "WHERE turn_id = $1", turn_id, json.dumps(record))


async def open_pr_fixes(pool) -> List[Dict[str, Any]]:
    """Orion's review turns whose fix turn is running or still has to start, oldest first, with their thread.
    ``superseded``: Orion has reviewed the thread again since. A closing note or an unreadable reply is no new review."""
    rows = await pool.fetch(
        "SELECT t.turn_id, t.body, t.roundup_id, t.meta->'orion_pr_fix' AS fix, h.thread_id, h.title, h.branch, h.pr_number, "
        "EXISTS (SELECT 1 FROM orion_session_turn n WHERE n.thread_id = t.thread_id AND n.speaker = 'orion' AND n.seq > t.seq "
        "AND 'true' NOT IN (COALESCE(n.meta->>'requeued', ''), COALESCE(n.meta->>'unparsed', ''), "
        "COALESCE(n.meta->>'closing_note', ''))) AS superseded "
        "FROM orion_session_turn t JOIN orion_session_thread h ON h.thread_id = t.thread_id "
        "WHERE t.speaker = 'orion' AND t.meta->'orion_pr_fix'->>'state' IN ('due', 'running') ORDER BY t.seq")
    out = [dict(r) for r in rows]
    for row in out:
        _json_field(row, "fix")
    return out


async def pr_fix_writer_until(pool, now: datetime) -> Optional[datetime]:
    """Until when a fix turn whose end nobody read may still be writing in the sandbox, or None when none can be."""
    return await pool.fetchval(
        "SELECT max((meta->'orion_pr_fix'->>'writer_until')::timestamptz) FROM orion_session_turn "
        "WHERE speaker = 'orion' AND meta->'orion_pr_fix'->>'state' = 'ended' "
        "AND (meta->'orion_pr_fix'->>'writer_until')::timestamptz > $1", now)


async def set_pr_comment_url(pool, turn_id: str, url: str) -> None:
    await pool.execute("UPDATE orion_session_turn SET pr_comment_url = $2 WHERE turn_id = $1", turn_id, url)


async def accept_salvaged_review(pool, *, thread_id: str, turn_id: str, meta: Dict[str, Any], status: str) -> bool:
    """Take a held missing-judgment reply as the thread's review, after dead runs failed the thread. False, and nothing
    is changed, when the thread is no longer ``failed``: a session message came in and it will be read again.

    The turn gets a new ``seq``: it reaches the session only now, so a message sent before this must not count as the
    answer to it (the draft gate, keep-up and the pending read all compare ``seq``). ``created_at`` keeps its time."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            taken = await conn.fetchrow(
                "UPDATE orion_session_thread SET status = $2, status_reason = NULL, roundup_failures = 0, "
                "updated_at = now() WHERE thread_id = $1 AND status = 'failed' RETURNING thread_id", thread_id, status)
            if taken is None:
                return False
            await conn.execute("UPDATE orion_session_turn SET meta = $2::jsonb, seq = DEFAULT WHERE turn_id = $1",
                               turn_id, json.dumps(meta))
    return True


# Orion's questions stay pending until the thread moves on: a session that pulled them and exited
# without answering must not lose them for every later session on the branch. Each session is shown
# them once (``meta.delivered_to`` holds the session ids that claimed them), so a session's own later
# prompts do not repeat them. The thread moves on when a session writes on it after the questions, or
# Orion writes a later turn there (a closing note: a reply that arrived while Orion was reading sits
# BEFORE the question turn). "No questions" and closing notes ask nothing: shown once, to one session.
# Only turns claimed under this rule (``delivered_to`` present) and younger than
# ``REDELIVERY_MAX_AGE_SEC`` are handed out again: questions delivered before it shipped stay delivered.
MAX_DELIVERIES_PER_TURN = 20
REDELIVERY_MAX_AGE_SEC = 14 * 86400
_REDELIVERABLE_SQL = (
    "t.meta ? 'delivered_to' "
    "AND NOT (t.meta @> '{\"no_questions\": true}'::jsonb) AND NOT (t.meta @> '{\"closing_note\": true}'::jsonb) "
    "AND jsonb_array_length(t.meta->'delivered_to') < " + str(MAX_DELIVERIES_PER_TURN) + " "
    "AND t.created_at > now() - make_interval(secs => " + str(REDELIVERY_MAX_AGE_SEC) + ") "
    "AND NOT EXISTS (SELECT 1 FROM orion_session_turn r WHERE r.thread_id = t.thread_id AND r.seq > t.seq "
    "AND (r.speaker = 'session' OR (r.speaker = 'orion' "
    "AND NOT (COALESCE(r.meta, '{}'::jsonb) @> '{\"requeued\": true}'::jsonb))))"
)


def _claimable_sql(session_param: str) -> str:
    """A turn a caller may be shown: never handed back, or (for a named session) a question turn no
    session has replied to and this session has not been shown."""
    return (f"(t.delivered_at IS NULL OR ({session_param} <> '' AND {_REDELIVERABLE_SQL} "
            f"AND NOT (COALESCE(t.meta->'delivered_to', '[]'::jsonb) ? {session_param})))")


async def pending_for(pool, *, session_id: str = "", branch: str = "", limit: int = 20) -> List[Dict[str, Any]]:
    """Orion's turns not yet handed back to THIS session, for the session that sent the thread (or any
    session that wrote on it) OR for the thread's branch. A question turn stays pending for a new
    session until a session replies on the thread (``_REDELIVERABLE_SQL``)."""
    rows = await pool.fetch(
        "SELECT t.turn_id, t.thread_id, t.body, t.meta, t.roundup_id, t.pr_comment_url, t.created_at, t.delivered_at, "
        f"h.title, h.branch, h.pr_number, h.pr_url, h.status, {_BACKFILL_SQL} "
        "FROM orion_session_turn t JOIN orion_session_thread h ON h.thread_id = t.thread_id "
        f"WHERE t.speaker = 'orion' AND {_claimable_sql('$1')} "
        "AND NOT (COALESCE(t.meta, '{}'::jsonb) @> '{\"requeued\": true}'::jsonb) AND ("
        " ($1 <> '' AND (h.session_id = $1 OR EXISTS (SELECT 1 FROM orion_session_turn s WHERE s.thread_id = t.thread_id"
        " AND s.speaker = 'session' AND s.session_id = $1)))"
        " OR ($2 <> '' AND h.branch = $2)) ORDER BY (t.delivered_at IS NOT NULL), t.seq LIMIT $3",
        session_id or "", branch or "", limit)
    return [_turn(r) for r in rows]


async def mark_delivered(pool, turn_ids: Sequence[str], *, session_id: str = "") -> int:
    """Claim turns for one caller. Returns how many this caller claimed (a turn is claimed once per
    session; without a session id, once in total). Atomic per row, so two hooks of one session never
    both show a turn."""
    rows = await pool.fetch(
        "UPDATE orion_session_turn t SET delivered_at = COALESCE(t.delivered_at, now()), meta = CASE WHEN $2 = '' "
        "THEN t.meta ELSE jsonb_set(COALESCE(t.meta, '{}'::jsonb), '{delivered_to}', "
        "COALESCE(t.meta->'delivered_to', '[]'::jsonb) || to_jsonb($2::text)) END "
        f"WHERE t.turn_id = ANY($1::text[]) AND t.speaker = 'orion' AND {_claimable_sql('$2')} "
        "AND NOT (COALESCE(t.meta, '{}'::jsonb) @> '{\"requeued\": true}'::jsonb) "
        "RETURNING t.turn_id", list(turn_ids), session_id or "")
    return len(rows)


def _shown_spec_turn(thread: Dict[str, Any], new: Sequence[Dict[str, Any]],
                     earlier: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The turn whose attachments the prompt shows (core.thread_section's rule): the newest NEW turn that carries
    any, else (not in answer phase) the newest earlier one."""
    for t in reversed(list(new)):
        if (t.get("meta") or {}).get("spec"):
            return t
    if thread.get("answer_phase"):
        return None
    for t in reversed(list(earlier)):
        if (t.get("meta") or {}).get("spec"):
            return t
    return None


# --- GitHub ------------------------------------------------------------------------------------


class GitHubCommenter:
    """One issue comment on a pull request, as Orion (GH_TOKEN / ORION_GITHUB_TOKEN in Hub's
    compose). Only ever on the configured repo: a session's ``pr_url`` never picks the target."""

    def __init__(self, repo: str, *, token_provider: Callable[[], str] = lambda: (
            os.environ.get("ORION_GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""),
            timeout_sec: float = 15.0, api_base: str = "https://api.github.com",
            guard_loader: Optional[Callable[[], Any]] = None,
            hashes_loader: Callable[[], set] = load_hashes) -> None:
        self.repo = repo.strip().strip("/")
        self._token_provider = token_provider
        self.timeout_sec = timeout_sec
        self.api_base = api_base.rstrip("/")
        # Mesh-edge check (orion/memory/mesh_edge.py, issue #3409): None = load from Postgres.
        self._guard_loader = guard_loader
        self._hashes_loader = hashes_loader

    async def public_copy(self, *texts: str) -> Tuple[List[str], Optional[str]]:
        """(``texts`` as they may be posted, None), or ([], why nothing may be posted). Fail closed.

        A quote from private memory refuses the post. A private name, or a sentence with words from Juniper's
        chat, is left out and the rest is posted: Orion's
        questions still reach the pull request, and the session reads them whole on the thread, which is not
        public (a review of PR #5747 named two children; the names were on the list, nothing here read it)."""
        from orion.memory.mesh_edge import MeshEdgeUnavailable, load_guard

        try:
            guard = await asyncio.to_thread(self._guard_loader or load_guard)
        except MeshEdgeUnavailable as exc:   # its words are plain, and name no words of hers
            return [], f"mesh_edge_unavailable: {exc}"
        try:
            hashes = self._hashes_loader()
        except (OSError, ValueError) as exc:
            return [], f"private_names_unavailable:{type(exc).__name__}"
        try:   # off the loop: the guard asks Postgres about words Juniper took back
            hits = await asyncio.to_thread(guard.find, "\n".join(texts))   # as written: a name taken out first would hide a quoted sentence
        except MeshEdgeUnavailable as exc:   # its words are plain, and name no words of hers
            return [], f"mesh_edge_unavailable: {exc}"
        if hits:
            return [], f"mesh_edge_leak:{len(hits)}"

        def without_chat() -> Tuple[List[Any], bool]:
            safe = [guard.redact_public(t, marker=LEFT_OUT) for t in texts]
            return safe, any(guard.public_hits(t) for t, _ in safe)   # a match across a word boundary can stay (``redact``)

        try:
            safe, left = await asyncio.to_thread(without_chat)
            if left:
                return [], "chat_words_not_removed"
        except MeshEdgeUnavailable as exc:
            return [], f"chat_words_unavailable: {exc}"
        copies = [leave_names_out(t, hashes, guard.names) for t, _ in safe]
        held, chat = sum(n for _, n in copies), sum(len(h) for _, h in safe)
        if held or chat:
            logger.info("session_thread_names_left_out lines=%d chat_words=%d", held, chat)
        return [t for t, _ in copies], None

    async def _checked(self, receipt: Dict[str, Any], *texts: str) -> Optional[List[str]]:
        """``public_copy`` with its outcome in ``receipt``: ``not_posted`` (why) or ``lines_left_out`` (how many)."""
        copies, refusal = await self.public_copy(*texts)
        # Lines that did not come through as they were: a cut may join two lines, so they are not compared by place.
        left_out = sum((Counter(was.split("\n")) - Counter(now.split("\n"))).total() for was, now in zip(texts, copies))
        if refusal or left_out:
            receipt.update({"not_posted": refusal} if refusal else {"lines_left_out": left_out})
        return None if refusal else copies

    @staticmethod
    def _failed(receipt: Dict[str, Any], why: str, *, sent: bool = False) -> None:
        """``why`` nothing was posted, alone in the receipt. ``sent``: GitHub was already asked to post and gave no
        usable answer, so the post may be there (``maybe_posted``)."""
        posted = receipt.get("posted_text")
        receipt.clear()
        receipt["maybe_posted" if sent else "not_posted"] = why
        if sent and posted:
            receipt["posted_text"] = posted

    async def post(self, pr_number: int, body: str, *, branch: Optional[str] = None,
                   receipt: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """The comment's URL, or None when it was not posted (no token, no repo, API error, or the
        number is not an OPEN pull request whose head branch is ``branch``: a session names the PR
        number, so Hub checks it before Orion's account writes anywhere). ``receipt`` is filled with what the
        privacy check did (_checked), and with why nothing was posted."""
        import httpx

        receipt = {} if receipt is None else receipt
        copies = await self._checked(receipt, body)
        if copies is None:
            logger.warning("session_thread_pr_comment_skipped pr=%s why=%s", pr_number, receipt["not_posted"])
            return None
        (body,) = copies
        receipt["posted_text"] = body
        token = (self._token_provider() or "").strip()
        if not token or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", self.repo):
            self._failed(receipt, "no_token" if not token else "bad_repo")
            logger.warning("session_thread_pr_comment_skipped pr=%s why=%s", pr_number, receipt["not_posted"])
            return None
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                   "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "orion-hub"}
        sent = False
        try:
            async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                pull = await client.get(f"{self.api_base}/repos/{self.repo}/pulls/{int(pr_number)}", headers=headers)
                why = self.target_refusal(pull.status_code, pull.json() if pull.status_code == 200 else {}, branch)
                if why:
                    self._failed(receipt, why)
                    logger.warning("session_thread_pr_comment_skipped pr=%s why=%s", pr_number, why)
                    return None
                sent = True
                resp = await client.post(
                    f"{self.api_base}/repos/{self.repo}/issues/{int(pr_number)}/comments",
                    headers=headers, json={"body": body})
        except Exception as exc:  # noqa: BLE001 -- the turn is already stored
            self._failed(receipt, f"github_error:{type(exc).__name__}",
                         sent=sent and not isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)))
            logger.warning("session_thread_pr_comment_failed pr=%s err=%s", pr_number, type(exc).__name__)
            return None
        if resp.status_code >= 300:
            self._failed(receipt, f"github_refused:http_{resp.status_code}")
            logger.warning("session_thread_pr_comment_refused pr=%s http=%s", pr_number, resp.status_code)
            return None
        try:
            url = str(resp.json().get("html_url") or "")
        except ValueError:
            url = ""
        if not url:
            self._failed(receipt, "no_url_in_the_answer", sent=True)
        return url or None


    async def open_issue(self, title: str, body: str, *, labels: Sequence[str] = (),
                         receipt: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """One issue on the configured repo, as Orion (a merged PR's post-merge findings). Its URL, or None
        when it was not filed (privacy refusal, no token, API error)."""
        import httpx

        receipt = {} if receipt is None else receipt
        copies = await self._checked(receipt, title, body)
        if copies is None:
            logger.warning("session_thread_issue_skipped why=%s", receipt["not_posted"])
            return None
        title, body = copies
        if not title.replace(LEFT_OUT, "").strip(" .:-"):   # nothing of the title came through
            title = "Follow-up from Orion's review"
        token = (self._token_provider() or "").strip()
        if not token or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", self.repo):
            self._failed(receipt, "no_token" if not token else "bad_repo")
            logger.warning("session_thread_issue_skipped why=%s", receipt["not_posted"])
            return None
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                   "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "orion-hub"}
        try:
            async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                resp = await client.post(f"{self.api_base}/repos/{self.repo}/issues", headers=headers,
                                         json={"title": title[:250], "body": body, "labels": list(labels)})
        except Exception as exc:  # noqa: BLE001
            self._failed(receipt, f"github_error:{type(exc).__name__}",
                         sent=not isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)))
            logger.warning("session_thread_issue_failed err=%s", type(exc).__name__)
            return None
        if resp.status_code >= 300:
            self._failed(receipt, f"github_refused:http_{resp.status_code}")
            logger.warning("session_thread_issue_refused http=%s", resp.status_code)
            return None
        try:
            url = str(resp.json().get("html_url") or "")
        except ValueError:
            url = ""
        if not url:
            self._failed(receipt, "no_url_in_the_answer", sent=True)
        return url or None

    async def pr_meta(self, pr_number: int, *, timeout_sec: float = 5.0) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """``(state, author_login, head_branch)`` for a pull request in one GitHub GET. Read-only; never raises."""
        import httpx

        token = (self._token_provider() or "").strip()
        if not token or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", self.repo):
            return None, None, None
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                   "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "orion-hub"}
        try:
            async with httpx.AsyncClient(timeout=min(self.timeout_sec, timeout_sec)) as client:
                pull = await client.get(f"{self.api_base}/repos/{self.repo}/pulls/{int(pr_number)}", headers=headers)
            data = pull.json() if pull.status_code == 200 else {}
            state = self.state_of(pull.status_code, data)
            login = str((data.get("user") or {}).get("login") or "").strip() if isinstance(data, dict) else ""
            branch = str((data.get("head") or {}).get("ref") or "").strip() if isinstance(data, dict) else ""
            return state, (login or None), (branch or None)
        except Exception as exc:  # noqa: BLE001 -- best effort
            logger.warning("session_thread_pr_state_failed pr=%s err=%s", pr_number, type(exc).__name__)
            return None, None, None

    async def pr_state(self, pr_number: int, *, timeout_sec: float = 5.0) -> Optional[str]:
        """``open``, ``closed`` or ``merged`` for a pull request of the configured repo, or None."""
        state, _, _ = await self.pr_meta(pr_number, timeout_sec=timeout_sec)
        return state

    @staticmethod
    def state_of(status_code: int, pull: Dict[str, Any]) -> Optional[str]:
        """A pull request's state from GitHub's ``GET /pulls/<n>``; None when it is not readable."""
        if status_code != 200:
            return None
        state = str(pull.get("state") or "")
        if state == "closed" and (pull.get("merged") or pull.get("merged_at")):
            return "merged"
        return state if state in ("open", "closed") else None

    @staticmethod
    def target_refusal(status_code: int, pull: Dict[str, Any], branch: Optional[str]) -> Optional[str]:
        """Why this number must not get Orion's comment, or None when it may."""
        if status_code != 200:
            return f"not_a_pull_request:http_{status_code}"
        if str(pull.get("state") or "") != "open":
            return f"pull_request_{pull.get('state') or 'unknown'}"
        head = str(((pull.get("head") or {}).get("ref")) or "")
        if not branch or head != branch:
            return "branch_mismatch"
        return None


# --- the loop ----------------------------------------------------------------------------------


class SessionRoundupLoop:
    def __init__(
        self,
        *,
        enabled: bool,
        pool_provider: Callable[[], Any],
        durable_client: Any,
        connections_provider: Callable[[], Dict[str, Any]] = lambda: {},
        commenter: Any = None,
        pr_comments: bool = True,
        interval_sec: float = 3600.0,
        tick_sec: float = 120.0,
        orion_timeout_sec: float = 7200.0,
        run_deadline_sec: float = 27000.0,
        prompt_max_chars: int = 100000,
        tz_name: str = "America/Denver",
        clock: Callable[[], datetime] = _now,
        backfill: Any = None,
        max_concurrent: int = 3,
        diff_reader: Any = None,
        finalize_reserve_sec: float = 330.0,
        review_brief_enabled: bool = False,
        orion_pr_fix_enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        # The most rounds in flight at once (HUB_SESSION_ROUNDUP_MAX_CONCURRENT). Each round holds one agent-class
        # GPU lease; rounds past the free seats wait in the GPU pool's queue.
        self.max_concurrent = min(8, max(1, int(max_concurrent)))
        # scripts/session_pr_backfill.GitHubPrReader: refreshes a PR thread's diff to the PR's head at round time (#4021).
        self._diff_reader = diff_reader
        # Hub's held-turn finalize reserve (HUB_CURIOSITY_HELD_TURN_FINALIZE_RESERVE_SEC): only for the prompt's
        # "about N minutes" line.
        self.finalize_reserve_sec = max(0.0, float(finalize_reserve_sec))
        self.last_recon: Dict[str, Any] = {}
        # Carry pointers whose round's run could not be read back (missing, or no text): the next round started
        # those threads from zero. Newest last, capped; counted on the recon summary (status()).
        self.carry_unreadable: List[Dict[str, Any]] = []
        self._recon_at: Optional[datetime] = None
        # scripts/session_pr_backfill.PrBackfill: opens the thread a PR's hook never delivered (issue #4062).
        self._backfill = backfill
        self._pool_provider = pool_provider
        self._durable = durable_client
        self._connections_provider = connections_provider
        self._commenter = commenter
        self.pr_comments = pr_comments
        # Code-review body-change briefs (BODY_CHANGE_REVIEW_BRIEF_ENABLED). Off: the round-up still runs,
        # and a fence is still peeled, but Hub stores no pending row and submits no pr.review_brief run.
        self.review_brief_enabled = bool(review_brief_enabled)
        # Fresh-session self-fix turns for Orion-authored PRs (orion_pr_fix.orion_turn).
        self.orion_pr_fix_enabled = bool(orion_pr_fix_enabled)
        self.interval_sec = max(60.0, float(interval_sec))
        self.tick_sec = tick_sec
        self.orion_timeout_sec = orion_timeout_sec
        self.run_deadline_sec = run_deadline_sec
        self.prompt_max_chars = max(MIN_PROMPT_CHARS, int(prompt_max_chars))
        # The budget a round is built to. Cut (down to MIN_PROMPT_CHARS) each time the GPU pool refuses a
        # round's prompt as too big for the lane (``core.is_sizing_refusal``); back to the setting
        # BUDGET_RESTORE_SEC after the last such refusal (the refusal can be brief: a role away) or on restart.
        self.budget_chars = self.prompt_max_chars
        self._budget_cut_at: Optional[datetime] = None
        # The budget each round in flight was built to (this process only): a sizing refusal of a round built
        # BEFORE another round's refusal already cut the budget does not cut it a second time.
        self._round_budget: Dict[str, int] = {}
        # Rounds whose threads went back to held while their run was not yet final (an overdue round's cancel is
        # seen by durable-runs at the run's next lease heartbeat, up to DURABLE_RUNS_LEASE_HEARTBEAT_SEC later): round
        # id -> when. Counted in _in_flight so Hub never starts a round past max_concurrent while the old run still
        # holds a seat (Orion, PR #4134 r2 Q6). This process only: a restart forgets it (the run's own deadline and
        # durable-runs' cancel still end it).
        self._draining: Dict[str, datetime] = {}
        # round-up id -> _diff_heads of the threads it took (this process only; a restart forgets it, and the round's
        # records then say the head was not recorded).
        self._round_heads: Dict[str, Dict[str, Dict[str, Any]]] = {}
        # (round-up id, thread id) -> why that thread has no body map, for a round submitted again: the stored row keeps
        # no reason (this process only; after a restart the prompt says there is no map, without why).
        self._map_why: Dict[Tuple[str, str], str] = {}
        # A durable-runs outage: when it began, and the bucket it was last logged in (_durable_seen).
        self._durable_down_since: Optional[datetime] = None
        self._durable_down_warned: Optional[datetime] = None
        # The outages that ended (since, back), oldest first, those that ended in the last DURABLE_OUTAGES_KEEP_SEC
        # (at most DURABLE_OUTAGES_KEEP): the draft gate extends its no-answer wait by every one (pr_draft_gate;
        # Orion, PR #4205 r1 Q4). Hub memory only: a Hub restart forgets them (issue filed for a durable record).
        self._durable_outages: List[Tuple[datetime, datetime]] = []
        self._durable_flap_warned: Optional[datetime] = None
        # durable-runs' boot id as last read from its /health: a changed id on a durable_back line means the outage
        # was a restart, and Hub's log keeps that after durable-runs' own container (and log) is gone (Orion, PR #4268 r3 Q2).
        self._durable_boot_id: Optional[str] = None
        # When durable-runs last answered: a process that started after it is a restart, even one that crashed and
        # started again before Hub's first failed call (its startup sweep can take minutes).
        self._durable_last_ok: Optional[datetime] = None
        self.tz_name = tz_name
        self._clock = clock
        self._lock = asyncio.Lock()
        self._tasks: List[asyncio.Task] = []
        self.last_tick: Dict[str, Any] = {}
        self.last_claim: Dict[str, Any] = {}
        # Threads whose round in flight Juniper asked about in chat: their next Orion answer opens in chat.
        self._open_in_chat: set = set()
        # Threads whose round Hub cancelled for Juniper's ask (_release_if_run_stuck): exempt from the bucket rule once.
        # thread id -> when; an entry older than two intervals is dropped (Orion, PR #4817 r1 Q5), so a released thread
        # not taken soon after keeps no lasting exemption. In memory: after a restart they wait one bucket at most.
        self._released_for_ask: Dict[str, datetime] = {}
        # Round-ups already told "your review is being tried again", per (round, attempt).
        self._retry_noted: set = set()

    # -- lifecycle ------------------------------------------------------------------------------

    async def start(self) -> None:
        if not self.enabled:
            logger.info("session_roundup_loop_disabled")
            return
        self._tasks.append(asyncio.create_task(self._tick_loop(), name="session_roundup_tick"))
        logger.info("session_roundup_loop_started interval=%ss tick=%ss", self.interval_sec, self.tick_sec)

    async def stop(self) -> None:
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

    async def _tick_loop(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 -- one bad tick must not stop the loop
                logger.exception("session_roundup_tick_failed")
            await asyncio.sleep(self.tick_sec)

    # -- chat-driven PR review claim ------------------------------------------------------------

    async def claim_pr_review(self, *, pr_number: int, requested_by: str = "chat",
                              correlation_id: str = "", asked_words: str = "") -> Dict[str, Any]:
        """Juniper asked (Hub chat, the bus or HTTP) for Orion to review PR ``pr_number`` now.

        The same review as a round-up, started at once. Hub stores the ask as a session turn marked
        ``core.REVIEW_REQUEST_META`` on the PR's thread (opening the thread from GitHub when there is none), then
        submits a one-thread round with no bucket wait and no seat cap, urgent on the GPU pool. Whether or not the PR
        was already queued: this round is its review. It counts as one of Orion's 3 question rounds; past 3 it is still
        a full review whose questions Hub posts, because Juniper asked. A PR already in a round starts nothing new:
        that round's answer is the review. Orion's answer reaches chat like every round's (``_push_turn``)."""
        pool = self._pool_provider()
        if pool is None:
            raise RuntimeError("postgres_pool_unavailable")
        pr = int(pr_number)

        def done(**fields: Any) -> Dict[str, Any]:
            out = {"pr_number": pr, "requested_by": requested_by, "correlation_id": correlation_id, **fields}
            self.last_claim = out
            logger.info("session_review_claim_done pr=%s thread=%s outcome=%s by=%s", pr, out.get("thread_id"),
                        out.get("outcome"), requested_by)
            return out

        if not self.enabled:
            return done(ok=False, outcome="roundup_disabled",
                        receipt="Session round-up is off, so Hub cannot start Orion's review.")
        # GitHub intake runs outside the lock, so ticks are not starved while Hub reads the PR.
        ensure = await self._ensure_pr_thread_for_claim(pool, pr, requested_by=requested_by)
        if not ensure.get("ok"):
            return done(ok=False, outcome=str(ensure.get("outcome") or "ensure_failed"),
                        receipt=str(ensure.get("error") or "Could not open a session thread for that PR."))
        thread = ensure["thread"]
        tid = str(thread["thread_id"])
        async with self._lock:
            thread = await get_thread(pool, tid) or thread
            if thread.get("status") == core.STATUS_READING:
                thread = await self._release_if_run_stuck(pool, thread)
            if thread.get("status") == core.STATUS_READING:
                turns = await thread_turns(pool, [tid])
                used = core.question_rounds_used(turns, exclude_roundup=thread.get("last_roundup_id"))
                if used < core.MAX_QUESTION_ROUNDS_PER_THREAD:
                    # The round in flight is a full review already: it is the review she asked for. Its answer
                    # opens in chat like an asked-for one (in memory only: a Hub restart mid-round loses that).
                    self._open_in_chat.add(tid)
                    await self._note_review_ask(pool, tid, pr, requested_by, correlation_id, asked_words, "already_reading")
                    return done(ok=True, outcome="already_reading", thread_id=tid, started=None,
                                receipt=core.review_request_receipt(pr, "already_reading"))
                # The round in flight only reads answers (the 3 rounds are used). Her ask waits on the thread, and
                # the round after this one is her full review (tick: no seat cap, at the next bucket at most).
                note = await self._store_review_request(pool, thread, pr, requested_by, correlation_id, asked_words)
                self._open_in_chat.add(tid)   # the answers-only round ends first: show it where she asked too
                outcome = "queued_after_current" if note else "not_started"
                return done(ok=bool(note), outcome=outcome, thread_id=tid, started=None,
                            receipt=core.review_request_receipt(pr, outcome, detail="" if note else "intake_refused"))
            note = await self._store_review_request(pool, thread, pr, requested_by, correlation_id, asked_words)
            if note is None:
                # No marked ask turn (intake refused it, e.g. the thread holds the unread maximum): the round still
                # starts, so remember the thread here, or her answer would land as a collapsed line (Orion, PR #4815 r3 Q3).
                self._open_in_chat.add(tid)
            try:
                force = await self._force_start_thread(pool, tid)
            except Exception as exc:  # noqa: BLE001 -- the ask stays unread: the next tick starts it
                logger.warning("session_review_claim_force_failed pr=%s err=%s", pr, type(exc).__name__)
                force = {"error": type(exc).__name__}
        # Started: the round was submitted (a fast run may already be applied). waiting / error: the ask is unread and
        # held, so the next tick starts it. failed: the run was refused at once (a strike; the next round-up retries).
        # skipped: nothing will start (nothing unread to read, or it does not fit).
        if force.get("failed"):
            outcome, detail = "failed", str(force.get("why") or "")
        elif force.get("skipped"):
            outcome, detail = "not_started", str(force.get("skipped"))
        elif force.get("started") and not str(force.get("for") or "").startswith("durable_runs"):
            outcome, detail = "started", ""   # submitted; "waiting" for orion_run:running is the run going
        elif force.get("waiting") or force.get("error") or force.get("started"):
            outcome, detail = "waiting", str(force.get("for") or force.get("waiting") or force.get("error"))
        else:
            outcome, detail = "not_started", "unknown"
        if outcome == "not_started" and not note:
            detail = f"{detail}; Hub could not store the ask"
        receipt = core.review_request_receipt(pr, outcome, detail=detail, check_every_sec=self.tick_sec)
        if ensure.get("created"):
            receipt += "\nHub opened a new session thread for this PR from GitHub."
        return done(ok=outcome in ("started", "waiting"), outcome=outcome, thread_id=tid,
                    started=force.get("started"), created_thread=bool(ensure.get("created")), receipt=receipt,
                    force={k: force.get(k) for k in ("started", "waiting", "for", "skipped", "error", "failed", "why")
                           if k in force})

    async def _release_if_run_stuck(self, pool, thread: Dict[str, Any]) -> Dict[str, Any]:
        """A thread Juniper asks about is ``reading``: is its round really reviewing it? Two cases are not:
        - a dead run (``core.stuck_run_reason``: retrying with no lease and no event for 15 min, issue #4816). Without
          this Hub would answer "already reviewing" until the run's deadline (5 h);
        - a run still queued for a GPU whose turn never began (``core.run_not_started``), unless it is already her
          own asked-for round. It waits at system priority; her ask is urgent and runs now.
        Either is cancelled and its round failed with no strike, so its threads are held again and her ask starts a
        real review now. The round's other threads skip the once-a-bucket rule, so the next tick reads them. A run
        whose turn began is never cancelled. Any error: the thread as it was."""
        roundup_id = str(thread.get("last_roundup_id") or "")
        if not roundup_id:
            return thread
        try:
            # Bounded: this runs under the loop's lock, and a sick durable-runs must not hold her reply or the tick
            # (Orion, PR #4817 r1 Q9). The cancel after it keeps the client's own 15 s timeout.
            run = await asyncio.wait_for(self._durable.get_run(roundup_id), timeout=RUN_READ_FOR_ASK_SEC)
        except Exception as exc:  # noqa: BLE001 -- unreadable: trust the round as before
            logger.warning("session_review_claim_run_unreadable roundup=%s err=%s", roundup_id, type(exc).__name__)
            return thread
        why = core.stuck_run_reason(run, self._clock())
        if why is None and core.run_not_started(run):
            turns = await thread_turns(pool, [str(thread["thread_id"])])
            if not core.is_review_request([t for t in turns if t.get("roundup_id") == roundup_id]):
                why = "not_started_on_gpu"
        if why is None:
            return thread
        seat_free = await self._cancel_run(roundup_id)
        # An outage reason (orion_run_cancelled:...): no strike on any thread of the round, quiet Hub line.
        released = await self._round(pool, roundup_id)
        await self._fail(pool, roundup_id, f"{core.STUCK_CANCEL_REASON}:{why}" + (f":for_pr_{int(thread['pr_number'])}" if thread.get("pr_number") else ""))
        # Its other threads lost their place for her ask, not by a failure of theirs: the next tick may read them in
        # this same bucket (in memory: after a restart they wait for the next bucket, at most one interval).
        now = self._clock()
        self._released_for_ask.update(
            {str(t["thread_id"]): now for t in released[0] if t["thread_id"] != thread["thread_id"]})
        if not seat_free:
            self._draining[roundup_id] = self._clock()
        logger.warning("session_review_claim_released_stuck_run roundup=%s thread=%s why=%s seat_free=%s",
                       roundup_id, thread["thread_id"], why, seat_free)
        return await get_thread(pool, str(thread["thread_id"])) or thread

    async def _store_review_request(self, pool, thread: Dict[str, Any], pr: int, requested_by: str,
                                    correlation_id: str, asked_words: str = "") -> Optional[Dict[str, Any]]:
        """Juniper's ask as a session turn marked ``core.REVIEW_REQUEST_META``. None when Hub refused or dropped it.
        The text carries the time and a fresh id, so intake's digest never drops a second ask as the same message.
        It also carries her words: the claim ends her turn, so ``chat_history_log`` never holds them."""
        try:
            note = await self.intake(
                session_id="hub-chat-review-request", session_name="Juniper in Hub chat",
                title=f"Juniper asked: review PR #{pr} now",
                body=self._review_ask_body(pr, requested_by, correlation_id, asked_words),
                pr_number=pr, pr_url=thread.get("pr_url"), branch=thread.get("branch"),
                thread_id=str(thread["thread_id"]), review_request=True)
        except IntakeRefused as exc:
            # Too many unread messages on the thread: those are still read in the next round, without the mark.
            logger.warning("session_review_claim_note_refused pr=%s thread=%s err=%s", pr, thread["thread_id"], exc)
            await self._note_review_ask(pool, str(thread["thread_id"]), pr, requested_by, correlation_id, asked_words,
                                        "intake_refused")
            return None
        if not note or note.get("duplicate"):
            return None
        return note

    def _review_ask_body(self, pr: int, requested_by: str, correlation_id: str, asked_words: str) -> str:
        words = core.one_line(asked_words, 400)
        return (f"Juniper asked in Hub chat at {self._clock().isoformat(timespec='seconds')} that Orion review "
                f"pull request #{pr} now (requested_by={requested_by}, correlation_id={correlation_id or '-'}, "
                f"ask={_new_id()[:12]})." + (f' Her words: "{words}"' if words else ""))

    async def _note_review_ask(self, pool, thread_id: str, pr: int, requested_by: str, correlation_id: str,
                               asked_words: str, why: str) -> None:
        """A record of an ask that stored no ask turn (issue #5133). A Hub line: rounds read only session turns, so it
        never starts a review. A failed write never costs her the reply."""
        try:
            await add_hub_line(pool, thread_id=thread_id, meta={core.REVIEW_ASK_NOTED_META: why},
                               body=self._review_ask_body(pr, requested_by, correlation_id, asked_words))
        except Exception as exc:  # noqa: BLE001 -- the log line of the ask still has her words
            logger.warning("session_review_claim_ask_not_noted pr=%s thread=%s err=%s", pr, thread_id, type(exc).__name__)

    async def _force_start_thread(self, pool, thread_id: str) -> Dict[str, Any]:
        """Submit a round that holds only ``thread_id``, now: no bucket wait, no seat cap (Juniper asked)."""
        thread = await get_thread(pool, thread_id)
        if not thread or thread.get("status") != core.STATUS_HELD:
            return {"skipped": "not_held", "status": (thread or {}).get("status")}
        turns = await thread_turns(pool, [thread_id])
        cands = [c for c in self._candidates([thread], turns) if c[1]]
        if not cands:
            return {"skipped": "no_unread_session_turns"}
        in_flight = await self._in_flight(pool)
        start = core.bucket_start(self._clock(), self.interval_sec)
        free = await self._free_roundup_id(pool, start, max(1, len(in_flight) + 1))
        if free is None:
            return {"waiting": "durable_runs:id_check"}
        roundup_id, _slot = free
        selection = core.select_for_prompt(cands, budget_chars=self.budget_chars, nonce=fence_nonce(roundup_id))
        if not selection.sections:
            return {"skipped": "nothing_fits"}
        await mark_round(pool, roundup_id, selection.thread_ids, [t["turn_id"] for t in cands[0][1]])
        logger.info("session_review_claim_force_started roundup=%s thread=%s in_flight=%s", roundup_id, thread_id,
                    len(in_flight))
        return {"started": roundup_id,
                **await self._submit(pool, roundup_id, map_wait_sec=BODY_MAP_WAIT_FOR_ASK_SEC)}

    async def _ensure_pr_thread_for_claim(
        self, pool, pr_number: int, *, requested_by: str
    ) -> Dict[str, Any]:
        """Return an existing thread for ``pr_number``, or intake one from GitHub. ``ok`` False on failure."""
        existing = await threads_for_pr(pool, pr_number)
        if existing:
            return {"ok": True, "thread": existing[0], "created": False}

        reader = self._diff_reader or (getattr(self._backfill, "reader", None) if self._backfill else None)
        if reader is None:
            return {
                "ok": False,
                "outcome": "no_github_reader",
                "error": "No GitHub reader is configured on Hub, so a missing PR thread cannot be opened.",
            }
        not_ready = getattr(reader, "ready", lambda: None)()
        if not_ready is not None:
            return {
                "ok": False,
                "outcome": "github_not_ready",
                "error": f"Hub's GitHub reader is not ready: {core.one_line(not_ready, 120)}",
            }

        from scripts import session_pr_backfill as backfill_mod
        from orion.session_threads import pr_message

        try:
            async with reader.client() as client:
                pull = await reader.pull(client, int(pr_number))
                if pull is None:
                    return {
                        "ok": False,
                        "outcome": "pr_not_found",
                        "error": f"GitHub has no pull request #{int(pr_number)} in Hub's configured repo.",
                    }
                if str(pull.get("state") or "") == "closed" and not pull.get("merged_at"):
                    return {
                        "ok": False,
                        "outcome": "pr_closed",
                        "error": f"Pull request #{int(pr_number)} is closed without a merge; not claiming it.",
                    }
                files = await reader.files(client, int(pr_number))
                specs = []
                for path in pr_message.spec_paths(files):
                    text = await reader.file_text(client, path, pull.get("head_sha") or "")
                    if text and text.strip():
                        specs.append({"path": path, "text": text})
                diff = None
                if pr_message.code_paths(files):
                    diff = pr_message.diff_attachment(
                        int(pr_number), await reader.diff(client, int(pr_number)), files,
                        head_sha=pull.get("head_sha") or "")
                reason = (
                    backfill_mod.REASON_MERGED if pull.get("merged_at") else backfill_mod.REASON_MISSED
                )
                opener = (
                    f"Hub chat claim ({requested_by}): Juniper asked Orion to review pull request "
                    f"#{int(pr_number)} now. Hub opened the session thread from GitHub with {{what}}."
                )
                message = pr_message.build_message(
                    number=int(pr_number),
                    url=pull.get("url") or "",
                    title=pull.get("title") or "",
                    branch=pull.get("branch") or "",
                    files=files,
                    diff=diff,
                    specs=specs,
                    session_id="hub-chat-claim",
                    session_name="Hub chat review claim",
                    opener=opener,
                )
                if message is None:
                    message = pr_message.build_message(
                        number=int(pr_number),
                        url=pull.get("url") or "",
                        title=pull.get("title") or "",
                        branch=pull.get("branch") or "",
                        files=files,
                        diff=None,
                        specs=[],
                        session_id="hub-chat-claim",
                        session_name="Hub chat review claim",
                        note=(
                            opener.replace("{what}", "no attachment")
                            + f" Hub could not read attachment text. Read it with: gh pr view {int(pr_number)}."
                        ),
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning("session_review_claim_github_failed pr=%s err=%s", pr_number, type(exc).__name__)
            return {
                "ok": False,
                "outcome": "github_failed",
                "error": f"Could not load PR #{int(pr_number)} from GitHub ({type(exc).__name__}).",
            }

        try:
            result = await self.intake(**message, backfill_reason=reason)
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "outcome": "intake_failed",
                "error": f"Could not store the claim message for PR #{int(pr_number)}: {type(exc).__name__}.",
            }
        thread = (result or {}).get("thread")
        if not thread:
            return {
                "ok": False,
                "outcome": "intake_empty",
                "error": f"Intake returned no thread for PR #{int(pr_number)}.",
            }
        return {"ok": True, "thread": thread, "created": True, "reason": reason}

    # -- intake ---------------------------------------------------------------------------------

    async def intake(self, *, session_id: str, title: str, body: str, spec: Sequence[Dict[str, str]] = (),
                     session_name: Optional[str] = None, worktree: Optional[str] = None, branch: Optional[str] = None,
                     pr_number: Optional[int] = None, pr_url: Optional[str] = None,
                     thread_id: Optional[str] = None, waiver: bool = False,
                     backfill_reason: Optional[str] = None,
                     review_request: bool = False) -> Optional[Dict[str, Any]]:
        """Store one session message with Hub's receipt and show both. None: ``thread_id`` unknown.
        ``waiver``: the draft gate's record that Orion's review was waived (``meta.waiver``).
        ``backfill_reason``: Hub's backfill sent it, not a session (``meta.backfill``; the prompt says so).
        ``review_request``: Juniper's chat ask to review the PR now (``meta.review_request``, ``claim_pr_review``).
        Raises ``ValueError`` for a message with nothing in it. No GPU, no model."""
        pool = self._pool_provider()
        if pool is None:
            raise RuntimeError("postgres_pool_unavailable")
        notes: List[str] = []
        body_text, body_cut = core.cap_text((body or "").strip(), core.BODY_MAX_CHARS, what="message")
        if body_cut:
            notes.append(f"Hub cut the message to {core.BODY_MAX_CHARS} characters.")
        specs: List[Dict[str, Any]] = []
        # A pull request's code diff never counts toward core.MAX_SPECS: only spec files are dropped.
        items = list(spec or [])
        diffs = [i for i in items if (i or {}).get("kind") == core.ATTACHMENT_DIFF][:1]
        spec_items = [i for i in items if (i or {}).get("kind") != core.ATTACHMENT_DIFF]
        for item in diffs + spec_items[: core.MAX_SPECS]:
            text = str((item or {}).get("text") or "").strip()
            path = core.one_line((item or {}).get("path"), 500)
            if not text:
                continue
            if (item or {}).get("kind") == core.ATTACHMENT_DIFF:
                # A PR's code diff: cut like a message, and say how to get the whole diff.
                full = text
                text, cut = core.cap_text(text, core.DIFF_MAX_CHARS, what="diff")
                if cut:
                    dropped = core.diff_files_not_shown(full, text)
                    if dropped:
                        names = ", ".join(dropped[:40]) + (f" and {len(dropped) - 40} more" if len(dropped) > 40 else "")
                        text = text[:-1] + f" Not shown, or shown only in part: {names}.]"
                    if pr_number:
                        text = text[:-1] + " " + core.diff_rest_note(int(pr_number)) + "]"
                    notes.append(f"Hub cut the pull request diff to {core.DIFF_MAX_CHARS} characters"
                                 + (f" (the rest: `gh pr diff {int(pr_number)}`)." if pr_number else "."))
                specs.append({"path": path, "text": text, "cut": cut, "kind": core.ATTACHMENT_DIFF})
                continue
            text, cut = core.cap_spec(text, core.SPEC_MAX_CHARS, path=path, branch=core.one_line(branch, 300))
            if cut:
                notes.append(f"Hub cut the spec {path} to at most {core.SPEC_MAX_CHARS} characters "
                             "(its last line says where, and where the full text is).")
            specs.append({"path": path, "text": text, "cut": cut})
        if len(spec_items) > core.MAX_SPECS:
            notes.append(f"Hub kept the first {core.MAX_SPECS} spec files and dropped the rest.")
        if not body_text and not specs:
            raise IntakeRefused("empty_message")
        title = core.one_line(title, core.TITLE_MAX_CHARS)
        if not title:
            raise IntakeRefused("empty_title")
        source_ref = f"pr:{int(pr_number)}" if pr_number else f"note:{_new_id()}"
        digest = message_digest(body_text, specs)
        before = await intake_precheck(pool, thread_id=thread_id, source_ref=source_ref)
        existing = before["thread"]
        if thread_id and existing is None:
            return None
        create_only = bool(backfill_reason)
        if create_only and (existing is not None or thread_id):
            # Hub's backfill only ever opens a NEW thread: a thread a session made is never re-held or re-owned.
            return {"thread": existing, "turn": None, "receipt": None, "duplicate": True, "thread_exists": True}
        now = self._clock()
        next_at = core.next_roundup_at(now, self.interval_sec)
        if existing is not None and before["last_digest"] == digest:
            # The same message again (a hook that fired twice, a retried send): nothing new to read.
            text = (f"Hub already has this exact message as the newest one on thread {existing['thread_id']} "
                    f"(status: {existing['status']}). Nothing new was stored.")
            return {"thread": existing, "turn": None, "receipt": {"turn_id": None, "body": text}, "duplicate": True,
                    "next_roundup_at": next_at, "roundup_enabled": self.enabled}
        if existing is None and before["held_threads"] >= core.MAX_HELD_THREADS:
            raise IntakeRefused(f"too_many_held_threads:{before['held_threads']}", too_many=True)
        if before["unread"] >= core.MAX_UNREAD_TURNS_PER_THREAD:
            raise IntakeRefused(f"too_many_unread_messages_on_thread:{before['unread']}", too_many=True)
        kind = core.KIND_PR_SPEC if pr_number else core.KIND_NOTE
        result = await add_message(
            pool, thread_id=thread_id, source_ref=source_ref,
            kind=kind, title=title, session_id=core.one_line(session_id, 128) or "unknown",
            session_name=core.one_line(session_name, 200) or None, worktree=core.one_line(worktree, 500) or None,
            branch=core.one_line(branch, 300) or None, pr_number=int(pr_number) if pr_number else None,
            pr_url=core.one_line(pr_url, 300) or None, spec_paths=[s["path"] for s in specs], body=body_text,
            meta={**({"spec": specs} if specs else {}), "digest": digest, **({"waiver": True} if waiver else {}),
                  **({"backfill": True, "backfill_reason": core.one_line(backfill_reason, 60)} if backfill_reason else {}),
                  **({core.REVIEW_REQUEST_META: True} if review_request else {})},
            receipt=lambda tid: core.receipt_text(thread_id=tid, next_at=next_at, roundup_enabled=self.enabled,
                                                  cut_notes=notes, tz_name=self.tz_name,
                                                  answer_phase=bool(before["answer_phase"]) and not review_request,
                                                  reading_now=bool(existing and existing["status"] == core.STATUS_READING)),
            create_only=create_only)
        if result is None:
            if create_only:   # a hook's thread appeared after the precheck: it wins, nothing was written
                return {"thread": None, "turn": None, "receipt": None, "duplicate": True, "thread_exists": True}
            return None
        thread = result["thread"]
        self._push_turn(thread, result["turn"])
        self._push_turn(thread, result["receipt"])
        if existing is not None and existing["session_id"] != thread["session_id"]:
            logger.info("session_thread_sender_changed thread=%s from=%s to=%s", thread["thread_id"],
                        existing["session_id"], thread["session_id"])
        logger.info("session_thread_message thread=%s kind=%s session=%s pr=%s specs=%s", thread["thread_id"],
                    thread["kind"], thread["session_id"], thread.get("pr_number"), len(specs))
        return {**result, "duplicate": False, "next_roundup_at": next_at, "roundup_enabled": self.enabled,
                "answer_phase": bool(before["answer_phase"])}

    async def pr_numbers_with_threads(self, pool, pr_numbers: Sequence[int]) -> set:
        """For the backfill (scripts/session_pr_backfill.py): which of these PRs already have a thread."""
        return await pr_numbers_with_threads(pool, pr_numbers)

    # -- the tick -------------------------------------------------------------------------------

    async def tick(self) -> Dict[str, Any]:
        """Advance every round in flight, then start new rounds while fewer than ``max_concurrent`` are in flight."""
        pool = self._pool_provider()
        if pool is None:
            self.last_tick = {"at": self._clock().isoformat(), "skipped": "no_pool"}
            return self.last_tick
        if self._lock.locked():
            self.last_tick = {"at": self._clock().isoformat(), "skipped": "busy"}
            return self.last_tick
        began = self._clock()
        async with self._lock:
            result = await self._tick(pool)
        took = (self._clock() - began).total_seconds()
        if took > self.tick_sec:
            # Every round in flight is polled, and every finished one applied (PR comments, 15 s per call), in one
            # tick. The loop awaits each tick before it sleeps, so a slow tick delays the next one (no tick is
            # skipped, and a finished round's reply is applied inside the slow tick itself). Seen, not hidden.
            logger.warning("session_roundup_tick_slow took=%.1fs tick_sec=%s rounds=%s", took, self.tick_sec,
                           len(result.get("rounds") or []))
        recon = await self._maybe_recon(pool)
        if recon is not None:
            result = {**result, "recon": recon}
        if self._backfill is not None:
            # After the round's step and outside its lock (GitHub reads take seconds; intake takes no lock).
            # A PR found now waits for the next bucket like any new message.
            backfilled = await self._backfill.maybe_run(self, pool)
            if backfilled is not None:
                result = {**result, "backfill": backfilled}
        self.last_tick = {"at": self._clock().isoformat(), **result}
        return self.last_tick

    async def _in_flight(self, pool) -> List[str]:
        """The rounds in flight: every round-up id a ``reading`` thread carries (a thread is in one round at most),
        plus every round still draining (``_draining``: its threads are held again, its run may still hold a seat)."""
        reading = {t["last_roundup_id"] for t in await threads_with_status(pool, core.STATUS_READING)
                   if t.get("last_roundup_id")}
        return sorted(reading | set(self._draining))

    async def _check_draining(self, roundup_id: str) -> Dict[str, Any]:
        """A draining round: drop it once its run is final (or DRAIN_MAX_SEC passed); otherwise ask durable-runs to
        cancel it again (the first cancel may have failed) and keep counting its seat. A run that holds no seat now
        (waiting, paused) stays counted too: until a cancel lands it can still be granted one. A run durable-runs
        says it does not have (404) stays counted until the cap: Hub saw this run before, and durable-runs never
        deletes a run row (durable_admission_runs has no delete path), so a 404 here is an anomaly, not proof the
        seat is free (Orion, PR #4205 r1 Q2)."""
        since = self._draining.get(roundup_id) or self._clock()
        try:
            run = await self._durable.get_run(roundup_id)
        except Exception as exc:  # noqa: BLE001 -- unreachable: keep counting the seat, ask again next tick
            if (self._clock() - since).total_seconds() >= DRAIN_MAX_SEC:
                return self._give_up_drain(roundup_id, "unreadable")
            self._durable_seen(False, err=exc)
            return {"waiting": roundup_id, "for": f"draining:durable_runs:{type(exc).__name__}"}
        await self._durable_up()
        status = str((run or {}).get("status") or "")
        if run is not None and status in _FINAL_RUN_STATUSES:
            self._draining.pop(roundup_id, None)
            logger.info("session_roundup_seat_freed roundup=%s status=%s draining_sec=%.0f", roundup_id,
                        status or "not_found", (self._clock() - since).total_seconds())
            return {"drained": roundup_id, "status": status or "not_found"}
        if (self._clock() - since).total_seconds() >= DRAIN_MAX_SEC:
            return self._give_up_drain(roundup_id, status or ("not_found" if run is None else "unknown"))
        if run is None:
            logger.warning("session_roundup_drain_run_missing roundup=%s: durable-runs has no such run; its seat "
                           "stays counted until the drain cap", roundup_id)
            return {"waiting": roundup_id, "for": "draining:not_found"}
        # The first cancel may have failed: ask again, and read the run right after (_cancel_run). A cancel that
        # lands frees the slot in this tick.
        if await self._cancel_run(roundup_id):
            self._draining.pop(roundup_id, None)
            logger.info("session_roundup_seat_freed roundup=%s status=cancelled draining_sec=%.0f", roundup_id,
                        (self._clock() - since).total_seconds())
            return {"drained": roundup_id, "status": "cancelled"}
        return {"waiting": roundup_id, "for": f"draining:{status or 'unknown'}"}

    def _give_up_drain(self, roundup_id: str, status: str) -> Dict[str, Any]:
        self._draining.pop(roundup_id, None)
        logger.warning("session_roundup_drain_gave_up roundup=%s status=%s: its run did not end within %ss of its "
                       "cancel; Hub stops counting its seat", roundup_id, status, DRAIN_MAX_SEC)
        return {"drained": roundup_id, "status": f"gave_up:{status}"}

    async def _tick(self, pool) -> Dict[str, Any]:
        from orion.schemas.session_roundup_run import session_roundup_bucket, session_roundup_run_id

        if self._budget_cut_at is not None and (self._clock() - self._budget_cut_at).total_seconds() >= BUDGET_RESTORE_SEC:
            logger.info("session_roundup_budget_restored budget=%s", self.prompt_max_chars)
            self.budget_chars, self._budget_cut_at = self.prompt_max_chars, None
        results: List[Dict[str, Any]] = []
        results.extend(await self._advance_pr_fixes(pool))
        # Every round in flight advances on its own: one round's failure or slow run never blocks another.
        for roundup_id in await self._in_flight(pool):
            try:
                if roundup_id in self._draining:
                    results.append(await self._check_draining(roundup_id))
                    continue
                results.append(await self._poll(pool, roundup_id))
            except Exception as exc:  # noqa: BLE001 -- the next round still gets its step
                logger.exception("session_roundup_poll_failed roundup=%s", roundup_id)
                results.append({"waiting": roundup_id, "for": f"poll_error:{type(exc).__name__}"})
        in_flight = await self._in_flight(pool)
        held = await threads_with_status(pool, core.STATUS_HELD)
        if not held:
            return self._tick_result(results, in_flight, {"skipped": "nothing_held"})
        turns = await thread_turns(pool, [t["thread_id"] for t in held])
        # The clock is taken AFTER the read: a message stored while the read ran is newer than a
        # clock taken before it, and "arrived before this bucket started" would be judged on a stale now.
        now = self._clock()
        start = core.bucket_start(now, self.interval_sec)
        cands_all = [c for c in self._candidates(held, turns) if c[1]]
        # Threads Juniper asked for in chat (core.REVIEW_REQUEST_META on an unread turn: from the store, so a Hub
        # restart keeps them): no bucket wait, no seat cap, no wait after a strike, read again in the same bucket.
        force_ids = {c[0]["thread_id"] for c in cands_all if c[0].get("review_request")}
        seat_cap = self.max_concurrent   # soft concurrent cap for everything else
        if len(in_flight) >= seat_cap and not force_ids:
            return self._tick_result(results, in_flight, {"skipped": "at_capacity"})
        due = [c for c in cands_all if c[1][0]["created_at"] < start or c[0]["thread_id"] in force_ids]
        # A thread is read at most once a bucket: one whose round of THIS bucket failed waits for the next one.
        # Also a thread Juniper asked for: a failed round puts its ask back unread, and without this rule it would
        # be retried every tick (its 3 strikes gone in minutes, or a heat refusal retried for ever at urgent).
        # claim_pr_review's own start does not pass here, so the ask itself never waits for a bucket.
        cutoff = self._clock() - timedelta(seconds=2 * self.interval_sec)
        self._released_for_ask = {t: at for t, at in self._released_for_ask.items() if at >= cutoff}
        fresh = [c for c in due if session_roundup_bucket(c[0].get("last_roundup_id") or "") != start
                 or c[0]["thread_id"] in self._released_for_ask]
        # A thread with a strike waits core.STRUCK_THREAD_RETRY_SEC after it before its next round (asked-for too).
        spaced = [c for c in fresh if _waits_after_strike(c[0], now)]
        fresh = [c for c in fresh if c not in spaced]
        if not fresh:
            if spaced:
                return self._tick_result(results, in_flight, {"skipped": "struck_thread_waits", "due": len(due)})
            skip = {"skipped": "roundup_already_ran_this_hour", "due": len(due)} if due else {
                "skipped": "nothing_due", "held": len(held),
                "next_roundup_at": core.next_roundup_at(now, self.interval_sec).isoformat()}
            return self._tick_result(results, in_flight, skip)
        # Threads Juniper asked for first, then oldest held (FIFO).
        due = sorted(fresh, key=lambda c: (0 if c[0]["thread_id"] in force_ids else 1,
                                           c[1][0]["created_at"], c[0]["thread_id"]))
        slot = 1
        taken = 0
        # Up to seat_cap rounds at once, each with the oldest threads that fit its prompt. A thread in a
        # round is ``reading``, so it is never selected for a second round while the first is in flight.
        while due and (len(in_flight) < seat_cap or due[0][0]["thread_id"] in force_ids):
            free = await self._free_roundup_id(pool, start, slot)
            if free is None:
                results.append({"waiting": "new_round", "for": "durable_runs:id_check"})
                break   # durable-runs did not answer: an id cannot be proven unused, so no new round
            roundup_id, slot = free[0], free[1] + 1
            # A thread Juniper asked for is read alone: its review is not slowed by other threads in the prompt.
            pick = due[:1] if due[0][0]["thread_id"] in force_ids else due
            selection = core.select_for_prompt(pick, budget_chars=self.budget_chars, nonce=fence_nonce(roundup_id))
            if not selection.sections:
                logger.warning("session_roundup_nothing_fits roundup=%s due=%s budget=%s", roundup_id, len(due),
                               self.budget_chars)
                results.append({"skipped": "nothing_fits", "due": len(due)})
                if pick is not due:
                    # An asked-for thread that fits no prompt must not hold up every other thread on every tick: it
                    # stays held, and the threads behind it still get their rounds (Claude review of PR #4815).
                    due = due[1:]
                    continue
                break
            chosen = set(selection.thread_ids)
            for tid in chosen:
                self._released_for_ask.pop(tid, None)
            taken += len(chosen)
            await mark_round(pool, roundup_id, selection.thread_ids,
                             [t["turn_id"] for c in pick if c[0]["thread_id"] in chosen for t in c[1]])
            due = [c for c in due if c[0]["thread_id"] not in chosen]
            logger.info("session_roundup_started roundup=%s threads=%s waiting=%s", roundup_id, len(chosen), len(due))
            result = {"started": roundup_id, **await self._submit(pool, roundup_id)}
            results.append(result)
            # Counted from the store: a round _submit ended at once (refused, nothing left) holds no seat.
            in_flight = await self._in_flight(pool)
            if str(result.get("for") or "").startswith("durable_runs"):
                break   # durable-runs is not answering: no more rounds this tick
        # Threads due this tick that no round took (the cap, a prompt that could not hold them, durable-runs down):
        # still held, read by a later round. Named, so a late review is traceable.
        due_ids = {c[0]["thread_id"]: c[0].get("pr_number") for c in fresh}
        left = [t for t in await threads_with_status(pool, core.STATUS_HELD) if t["thread_id"] in due_ids]
        if left:
            # Arrivals vs taken (Orion, PR #4134 r3 Q5): due = threads due this tick, taken = put in a round, and how
            # long the oldest left one has waited. Every round starts with the oldest due thread (core.select_for_prompt),
            # so a thread is passed over only by threads that waited longer, plus younger ones that fit in a round's
            # leftover room; oldest_wait_min shows when that bound is long because the queue is long.
            left_ids = {t["thread_id"] for t in left}
            waits = [(now - c[1][0]["created_at"]).total_seconds() / 60 for c in fresh if c[0]["thread_id"] in left_ids]
            logger.info("session_roundup_left_held threads=%s prs=%s in_flight=%s due=%s taken=%s oldest_wait_min=%.0f",
                        ",".join(t["thread_id"] for t in left),
                        ",".join(str(t["pr_number"]) for t in left if t.get("pr_number")) or "-", len(in_flight),
                        len(fresh), taken, max(waits) if waits else 0.0)
        out = self._tick_result(results, in_flight, {} if results else {"skipped": "nothing_started"})
        out["left_held"] = [t["thread_id"] for t in left]
        return out

    async def _free_roundup_id(self, pool, start: datetime, slot: int) -> Optional[Tuple[str, int]]:
        """The first round-up id of this bucket, from ``slot`` on, that was never used: not on a thread or a turn
        (``roundup_exists``) and not a run durable-runs has. The second check matters when a round's id left the
        store (every thread released before its prompt was rebuilt) while its run exists: a 409 on that id would
        adopt the old run's reply for new threads. None: durable-runs could not be asked."""
        from orion.schemas.session_roundup_run import session_roundup_run_id

        while True:
            roundup_id = session_roundup_run_id(start, slot)
            if not await roundup_exists(pool, roundup_id):
                try:
                    existing = await self._durable.get_run(roundup_id)
                except Exception as exc:  # noqa: BLE001 -- durable-runs down: start nothing this tick
                    logger.warning("session_roundup_id_check_failed roundup=%s err=%s", roundup_id, type(exc).__name__)
                    self._durable_seen(False, err=exc)
                    return None
                await self._durable_up()
                if existing is None:
                    return roundup_id, slot
            slot += 1

    def _tick_result(self, results: List[Dict[str, Any]], in_flight: Sequence[str],
                     idle: Dict[str, Any]) -> Dict[str, Any]:
        """One tick's summary: the FIRST step taken (a round polled or started), every step under ``rounds``,
        and the rounds in flight. No step taken: ``idle`` (why nothing started)."""
        base = {**results[0], "rounds": results, **({"idle": idle} if idle else {})} if results else dict(idle)
        started = [r["started"] for r in results if r.get("started")]
        if started:
            base["started_rounds"] = started
        return {**base, "in_flight": len(in_flight)}

    @staticmethod
    def _candidates(threads: Sequence[Dict[str, Any]], turns: Sequence[Dict[str, Any]], *,
                    roundup_id: Optional[str] = None):
        """(thread, new session turns, earlier turns) per thread. New = not yet shown to Orion, or
        (``roundup_id`` given) the turns of that round. Hub's own lines are never shown to Orion.

        The thread comes back as a copy with ``answer_phase`` set (``core.in_answer_phase`` over ALL its
        Orion turns except this round's own): the prompt and the parser both read that one flag. It also
        carries ``question_rounds_used`` (same turns), so the prompt can say how many rounds are left."""
        out = []
        for thread in threads:
            # A re-queued uncut reply is never shown again: it holds other threads' sections.
            mine = [t for t in turns if t["thread_id"] == thread["thread_id"] and t["speaker"] != core.SPEAKER_HUB
                    and not (t.get("meta") or {}).get("requeued")]
            new = [t for t in mine if t["speaker"] == core.SPEAKER_SESSION and t.get("roundup_id") == roundup_id]
            first = min((t["seq"] for t in new), default=None)
            # Juniper's chat ask in this round's new turns: a full review, never an answer phase (it still counts).
            requested = core.is_review_request(new)
            phase = core.in_answer_phase(mine, exclude_roundup=roundup_id) and not requested
            if phase and first is not None:
                # Orion's question turn may sit AFTER a new message (one sent while Orion was reading):
                # every turn that is not new is shown, so Orion always sees its own questions.
                new_ids = {t["turn_id"] for t in new}
                earlier = [t for t in mine if t["turn_id"] not in new_ids
                           and not (t["speaker"] == core.SPEAKER_ORION and t.get("roundup_id") == roundup_id
                                    and roundup_id is not None)]
            else:
                earlier = [t for t in mine if first is not None and t["seq"] < first]
            used = core.question_rounds_used(mine, exclude_roundup=roundup_id)
            raw = [t for t in turns if t["thread_id"] == thread["thread_id"]]
            recorded = core.reviews_recorded(raw, exclude_roundup=roundup_id)
            review_number = recorded + 1
            post_merge = core.is_post_merge(raw)
            first_review = core.first_review_needed(
                {**thread, "answer_phase": phase, "review_request": requested, "post_merge": post_merge},
                raw)
            tries = core.judgment_missing_tries(raw)
            retry_note = ""
            newest = next((t for t in reversed(raw) if t.get("speaker") == core.SPEAKER_ORION
                           and not (t.get("meta") or {}).get("closing_note")), None)
            # A later draft the words check withheld is the last try then, and ``unposted_review_note`` carries it.
            if first_review and tries and tries[-1] is newest:
                last = tries[-1]
                retry_note = ("[Hub] Your last try at review 1/3 was missing a judgment heading"
                              f" ({(last.get('meta') or {}).get('judgment_missing_what') or 'a heading'}). "
                              f"{core.KEPT_TRY_MAY_BE_POSTED} "
                              "Here is what you wrote then:\n" + core.carried_draft(last))
            privacy_note = core.unposted_review_note(raw)
            asked_again = any((t.get("meta") or {}).get(core.JUDGMENT_MISSING_META)
                              and not (t.get("meta") or {}).get("requeued") and t.get("pr_comment_url")
                              for t in raw if t.get("speaker") == core.SPEAKER_ORION)
            numbered = bool(thread.get("pr_number")) and not post_merge
            out.append(({**thread, "answer_phase": phase, "question_rounds_used": used,
                         "review_request": requested, "review_number": review_number if numbered else 0,
                         "first_review": first_review, "post_merge": post_merge,
                         "judgment_retry_note": retry_note, "salvage_note": core.salvaged_review_note(raw),
                         "privacy_stop_note": privacy_note, "ask_judgment_again": asked_again and not first_review},
                        new, earlier))
        return out

    async def _with_pr_states(self, cands):
        """Each candidate's thread with ``pr_state`` and ``pr_author`` set from GitHub when Hub can read it:
        the prompt tells Orion when a thread's pull request is closed or merged (Hub comments only on an open one),
        and when Orion authored the PR themselves. Best effort."""
        meta_of = getattr(self._commenter, "pr_meta", None)
        state_of = getattr(self._commenter, "pr_state", None)
        numbers = sorted({int(c[0]["pr_number"]) for c in cands if c[0].get("pr_number")})
        if not self.pr_comments or (meta_of is None and state_of is None) or not numbers:
            return cands
        states: Dict[int, str] = {}
        authors: Dict[int, str] = {}
        branches: Dict[int, str] = {}
        if meta_of is not None:
            results = await asyncio.gather(*(meta_of(n) for n in numbers), return_exceptions=True)
            for n, r in zip(numbers, results):
                if isinstance(r, tuple) and len(r) == 3:
                    if isinstance(r[0], str):
                        states[n] = r[0]
                    if isinstance(r[1], str) and r[1].strip():
                        authors[n] = r[1].strip()
                    if isinstance(r[2], str):
                        branches[n] = r[2]
        else:
            results = await asyncio.gather(*(state_of(n) for n in numbers), return_exceptions=True)
            states = {n: r for n, r in zip(numbers, results) if isinstance(r, str)}
        stamped = []
        for thread, new, earlier in cands:
            if thread.get("pr_number"):
                n = int(thread["pr_number"])
                thread = {**thread, "pr_state": states.get(n), "pr_author": authors.get(n),
                          "head_branch": branches.get(n)}
                if thread.get("pr_state") == "merged":
                    thread["first_review"] = False
            stamped.append((thread, new, earlier))
        return stamped

    def work_minutes(self) -> int:
        """Roughly how many minutes Orion works in a round (the prompt's time line): the attempt, minus durable-runs'
        reply grace, the warm-up before the tool loop and the finalize reserve."""
        # durable-runs tells Hub the attempt minus 30 s (harness_step.TURN_REPLY_GRACE_SEC).
        left = float(self.orion_timeout_sec) - 30.0 - WARMUP_ALLOWANCE_SEC - self.finalize_reserve_sec
        return max(1, int(left // 60))

    async def _with_current_diffs(self, cands, heads: Optional[Dict[int, str]] = None):
        """Each PR thread's diff, refreshed to the pull request's head NOW (issue #4021). A diff attached when the
        thread opened goes stale once the branch moves; Orion then reviewed old code, or spent its turn finding the
        new code itself. Only the diff the prompt will show is replaced, only in this round's copy (the stored turn
        is untouched), and its header names the head commit. Best effort: on any error the attached diff stays,
        and its own header still names the commit it was taken at. ``heads``: filled with each head commit read here,
        so the spec refresh of the same round reads the same commit without asking GitHub again."""
        reader = self._diff_reader
        if reader is None:
            return cands
        not_ready = getattr(reader, "ready", lambda: None)()
        if not_ready is not None:
            return _all_with_stale_diff_note(cands, f"Hub's GitHub reader is not ready: {core.one_line(not_ready, 120)}")
        try:
            return await self._refresh_diffs(reader, cands, {} if heads is None else heads)
        except Exception as exc:  # noqa: BLE001 -- the attached diffs stay, each marked as possibly old
            logger.warning("session_roundup_diff_refresh_failed err=%s", type(exc).__name__)
            return _all_with_stale_diff_note(cands, type(exc).__name__)

    async def _refresh_diffs(self, reader, cands, heads: Dict[int, str]):
        from orion.session_threads import pr_message

        out = []
        async with reader.client() as client:
            for thread, new, earlier in cands:
                number = thread.get("pr_number")
                if not number or thread.get("pr_state") == "closed":
                    out.append((thread, new, earlier))
                    continue
                shown = _shown_spec_turn(thread, new, earlier)
                old = next((s for s in ((shown or {}).get("meta") or {}).get("spec") or []
                            if s.get("kind") == core.ATTACHMENT_DIFF), None)
                if shown is None or old is None:
                    out.append((thread, new, earlier))
                    continue
                try:
                    head = await reader.head_sha(client, int(number))
                    was = _DIFF_HEAD_RE.search(str(old.get("text") or "").split("\n", 1)[0])   # the header line only
                    if not head:
                        out.append(_with_stale_diff_note(thread, new, earlier, shown, old, number,
                                                         "GitHub gave no head commit"))
                        continue
                    heads[int(number)] = head
                    if was and head.startswith(was.group(1)):
                        out.append((thread, new, earlier))
                        continue
                    files = await reader.files(client, int(number))
                    text = pr_message.diff_attachment(int(number), await reader.diff(client, int(number)), files,
                                                      head_sha=head)
                except Exception as exc:  # noqa: BLE001 -- the attached diff stays, marked as possibly old
                    logger.warning("session_roundup_diff_refresh_failed pr=%s err=%s", number, type(exc).__name__)
                    out.append(_with_stale_diff_note(thread, new, earlier, shown, old, number, type(exc).__name__))
                    continue
                if not text:
                    out.append(_with_stale_diff_note(thread, new, earlier, shown, old, number,
                                                     f"the branch moved to {head[:12]} but GitHub gave an empty diff"))
                    continue
                full = text
                text, cut = core.cap_text(text, core.DIFF_MAX_CHARS, what="diff")
                if cut:
                    dropped = core.diff_files_not_shown(full, text)
                    if dropped:
                        names = ", ".join(dropped[:40]) + (f" and {len(dropped) - 40} more" if len(dropped) > 40 else "")
                        text = text[:-1] + f" Not shown, or shown only in part: {names}.]"
                    text = text[:-1] + " " + core.diff_rest_note(int(number)) + "]"
                fresh = {"path": f"current head {head[:12]}, refreshed by Hub at round time", "text": text,
                         "cut": cut, "kind": core.ATTACHMENT_DIFF}
                specs = [fresh if s is old else s for s in shown["meta"]["spec"]]
                swap = {**shown, "meta": {**shown["meta"], "spec": specs}}
                logger.info("session_roundup_diff_refreshed pr=%s was=%s head=%s", number,
                            was.group(1) if was else "-", head[:12])
                out.append((thread, [swap if t is shown else t for t in new],
                            [swap if t is shown else t for t in earlier]))
        return out

    async def _with_current_specs(self, cands, heads: Optional[Mapping[int, str]] = None):
        """Each PR thread's spec files, refreshed to the pull request's head NOW, on their own path.

        Runs for every PR thread whose prompt shows spec files: also with no code diff, and when the diff is
        already current. An attached spec does not say which commit it came from, so an unchanged head is no
        reason to skip it. GitHub reads per thread: one per spec file (at most core.MAX_SPECS), plus one for the
        head when ``heads`` (the diff refresh of this round) does not hold it. A thread stops at its first failed
        read. Each spec heading later names the commit it was read at. Best effort: on any error the old copy
        stays and the prompt says it may be old."""
        reader = self._diff_reader
        if reader is None or not hasattr(reader, "file_text"):
            return _all_with_stale_spec_note(cands, "Hub has no GitHub reader for spec files")
        not_ready = getattr(reader, "ready", lambda: None)()
        if not_ready is not None:
            return _all_with_stale_spec_note(cands, f"Hub's GitHub reader is not ready: {core.one_line(not_ready, 120)}")
        try:
            return await self._refresh_specs(reader, cands, heads or {})
        except Exception as exc:  # noqa: BLE001
            logger.warning("session_roundup_spec_refresh_failed err=%s", type(exc).__name__)
            return _all_with_stale_spec_note(cands, type(exc).__name__)

    async def _refresh_specs(self, reader, cands, heads: Mapping[int, str]):
        out = []
        async with reader.client() as client:
            for thread, new, earlier in cands:
                number = thread.get("pr_number")
                if not number or thread.get("pr_state") == "closed":
                    out.append((thread, new, earlier))
                    continue
                shown = _shown_spec_turn(thread, new, earlier)
                specs = list(((shown or {}).get("meta") or {}).get("spec") or [])
                spec_files = [s for s in specs if s.get("kind") != core.ATTACHMENT_DIFF and s.get("path")]
                if shown is None or not spec_files:
                    out.append((thread, new, earlier))
                    continue
                try:
                    head = heads.get(int(number)) or await reader.head_sha(client, int(number))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("session_roundup_spec_refresh_failed pr=%s err=%s", number, type(exc).__name__)
                    out.append(_with_stale_spec_note(thread, new, earlier, shown, number, type(exc).__name__))
                    continue
                if not head:
                    out.append(_with_stale_spec_note(thread, new, earlier, shown, number,
                                                     "GitHub gave no head commit"))
                    continue
                fresh_specs = []
                failed = None
                for spec in specs:
                    if spec.get("kind") == core.ATTACHMENT_DIFF or not spec.get("path"):
                        fresh_specs.append(spec)
                        continue
                    try:
                        text = await reader.file_text(client, str(spec["path"]), head)
                    except Exception as exc:  # noqa: BLE001
                        failed = type(exc).__name__
                        break
                    if text is None:
                        failed = f"GitHub gave no text for {spec['path']}"
                        break
                    capped, cut = core.cap_text(text, core.SPEC_MAX_CHARS, what="spec")
                    fresh_specs.append({**spec, "text": capped, "cut": cut, "head_sha": head})
                if failed:
                    out.append(_with_stale_spec_note(thread, new, earlier, shown, number, failed))
                    continue
                swap = {**shown, "meta": {**shown["meta"], "spec": fresh_specs}}
                logger.info("session_roundup_spec_refreshed pr=%s head=%s files=%s", number, head[:12],
                            len(spec_files))
                out.append((thread, [swap if t is shown else t for t in new],
                            [swap if t is shown else t for t in earlier]))
        return out

    async def _carried(self, pool, roundup_id: str, thread_ids: Sequence[str]) -> List[Tuple[str, str, set, Dict]]:
        """(earlier round-up id, its cut-short text, the threads pointing at it, what it covered: core.carry_covers)
        for the given threads, oldest first (core.carry_pointers). The text is read back from that round's durable
        run; one that cannot be read is skipped (logged)."""
        if not thread_ids:
            return []
        turns = await thread_turns(pool, thread_ids)
        pointers = core.carry_pointers(turns, thread_ids, self._clock())
        out: List[Tuple[str, str, set, Dict]] = []
        from orion.schemas.session_roundup_run import SESSION_ROUNDUP_STEP_KEY

        for rid in sorted(set(pointers.values())):
            try:
                run = await self._durable.get_run(rid)
            except Exception as exc:  # noqa: BLE001
                run, err = None, type(exc).__name__
            else:
                err = "not_found"
            text = str((((run or {}).get("harness_steps") or {}).get(SESSION_ROUNDUP_STEP_KEY) or {}).get("text") or "")
            if not text.strip():
                # The pointer is live but its work is gone: this round starts those threads from zero. Said on a
                # WARNING line and counted on the recon summary, never silent.
                tids = sorted(t for t, r in pointers.items() if r == rid)
                logger.warning("session_roundup_carry_unreadable roundup=%s from=%s err=%s threads=%s", roundup_id,
                               rid, err, ",".join(tids))
                if not any(u["from"] == rid for u in self.carry_unreadable):   # once per lost run, not per round
                    self.carry_unreadable = (self.carry_unreadable + [{
                        "at": self._clock().isoformat(), "roundup": roundup_id, "from": rid, "err": err,
                        "threads": tids}])[-20:]
                continue
            tids = {t for t, r in pointers.items() if r == rid}
            out.append((rid, text, tids, core.carry_covers(turns, rid, sorted(tids))))
        return out

    async def _maybe_recon(self, pool) -> Optional[Dict[str, Any]]:
        """core.recon once per RECON_INTERVAL_SEC: is every session message answered, failed with a recorded
        reason, or still young; is any round stuck; is any carried cut-short work pending or expired. An alert is a
        WARNING log line; the summary is on ``status()`` (Hub's debug surface). Never fails a tick."""
        now = self._clock()
        if self._recon_at is not None and (now - self._recon_at).total_seconds() < RECON_INTERVAL_SEC:
            return None
        self._recon_at = now
        try:
            threads = await recent_threads(pool, hours=RECON_LOOKBACK_HOURS, limit=2000)
            turns = await thread_turns(pool, [t["thread_id"] for t in threads]) if threads else []
            # The bounds the recon script uses too (core.recon_bounds): bucket wait + one whole round + grace.
            answer_max, reading_max = core.recon_bounds(self.run_deadline_sec)
            report = core.recon(threads, turns, now, answer_max_age_sec=answer_max, reading_max_age_sec=reading_max)
        except Exception as exc:  # noqa: BLE001
            logger.warning("session_roundup_recon_failed err=%s", type(exc).__name__)
            return None
        # A lost carry is news for as long as its pointer could have been used (the carry's own 24 h clock).
        unreadable = [u for u in self.carry_unreadable
                      if (now - datetime.fromisoformat(u["at"])).total_seconds() <= core.CARRY_MAX_AGE_SEC]
        report["alert"] = bool(report["alert"] or unreadable)
        report["counts"] = {**report["counts"], "carry_unreadable": len(unreadable)}
        bounds = {"run_deadline_sec": self.run_deadline_sec, "answer_max_age_sec": answer_max,
                  "reading_max_age_sec": reading_max}
        self.last_recon = {"at": now.isoformat(), "alert": report["alert"], "counts": report["counts"], "bounds": bounds,
                           "carry_unreadable": unreadable[-20:],
                           "overdue": report["overdue"][:20], "stuck": report["stuck"][:20],
                           "carry_expired": report["carry_expired"][:20]}
        # One line per hourly pass, alert or not, with the bounds it used: a quiet hour reads as "checked, fine",
        # not as "never ran" (Orion, #4254 r1 Q3). INFO when calm, WARNING on an alert.
        line = ("session_roundup_recon alert=%s overdue_after_h=%.2f stuck_after_h=%.2f run_deadline_sec=%.0f "
                "overdue=%s stuck=%s recorded_failures=%s pending=%s carry_pending=%s "
                "carry_expired=%s carry_unreadable=%s threads=%s")
        args = (report["alert"], answer_max / 3600, reading_max / 3600, float(self.run_deadline_sec),
                len(report["overdue"]), len(report["stuck"]), len(report["recorded_failures"]),
                report["pending"], len(report["carry_pending"]), len(report["carry_expired"]), len(unreadable),
                ",".join(r["thread_id"] for r in report["overdue"] + report["stuck"]) or "-")
        (logger.warning if report["alert"] else logger.info)(line, *args)
        for row in report["overdue"]:
            if row.get("alerted"):
                continue   # one Hub line per overdue message, not one an hour
            try:
                thread, turn = await add_hub_line(
                    pool, thread_id=row["thread_id"], body=core.overdue_text(age_sec=row["age_sec"]),
                    meta={"recon_overdue": True, "age_sec": row["age_sec"]})
                self._push_turn(thread, turn)
            except Exception as exc:  # noqa: BLE001
                logger.warning("session_roundup_recon_line_failed thread=%s err=%s", row["thread_id"], type(exc).__name__)
        return self.last_recon["counts"]

    async def _round(self, pool, roundup_id: str):
        threads = [t for t in await threads_with_status(pool, core.STATUS_READING) if t["last_roundup_id"] == roundup_id]
        turns = await thread_turns(pool, [t["thread_id"] for t in threads]) if threads else []
        cands = [c for c in self._candidates(threads, turns, roundup_id=roundup_id) if c[1]]
        cands.sort(key=lambda c: (c[1][0]["created_at"], c[0]["thread_id"]))
        return threads, cands

    async def _with_body_change_previews(self, pool, roundup_id: str, cands, *, wait_sec: float = BODY_MAP_WAIT_SEC):
        """Stamp ``body_change_organs`` on each diff thread and store the prompt-time map.

        The value is a list of organ ids, or None when the preview failed (the prompt then says
        ``organs: NONE`` and names no id). ``body_change_atlas_unavailable`` is set when the atlas
        itself could not be read, so ``(none)`` is not "touches nothing." A prior fence or brief
        failure is ``body_change_prior_reason``. A row already stored for this round is reused, so a
        restart does not show Orion a different map than the one already sent.
        ``wait_sec`` is for the whole round, not for each thread.
        """
        if not self.review_brief_enabled:
            return cands
        out = []
        deadline = asyncio.get_running_loop().time() + wait_sec
        for thread, new, earlier in cands:
            turns = list(new) + list(earlier)
            if not thread.get("pr_number") or not core.turns_have_code_diff(turns):
                out.append((thread, new, earlier))
                continue
            why: List[str] = []
            organs, atlas_down, prior = await self._ensure_brief_preview(
                pool, roundup_id, thread, deadline=deadline, why=why)
            out.append(({
                **thread,
                "body_change_map_error": why[0] if why else None,
                "body_change_organs": organs,
                "body_change_atlas_unavailable": atlas_down,
                "body_change_prior_reason": prior,
            }, new, earlier))
        return out

    async def _fetch_body_map_preview(self, pr_number: int, *, deadline: float,
                                      why: List[str]) -> Optional[Dict[str, Any]]:
        """The preview payload, or None when it failed or ``deadline`` (loop time) passed. None is not an empty map.
        On None, ``why`` gets the reason in plain words."""
        fn = getattr(self._durable, "body_map_preview", None)
        if fn is None:
            logger.warning("session_roundup_body_map_preview_failed pr=%s err=no_client", pr_number)
            why.append(MAP_UNREACHABLE)
            return None
        left = deadline - asyncio.get_running_loop().time()
        if left <= 0:
            logger.warning("session_roundup_body_map_preview_failed pr=%s err=round_wait_used_up", pr_number)
            why.append(MAP_NOT_READY)
            return None
        try:
            data = await asyncio.wait_for(fn(int(pr_number)), timeout=left)
        except Exception as exc:  # noqa: BLE001 -- a failed preview still lets the round-up run
            logger.warning(
                "session_roundup_body_map_preview_failed pr=%s err=%s detail=%s",
                pr_number, type(exc).__name__, core.one_line(str(exc), 200),
            )
            waited_out = isinstance(exc, asyncio.TimeoutError) or str(exc).startswith("ReadTimeout")
            answered = str(exc).startswith("http_")   # DurableRunsClient: an error status, so it did answer
            why.append(MAP_NOT_READY if waited_out else MAP_LOOKUP_FAILED if answered else MAP_UNREACHABLE)
            return None
        if not isinstance(data, dict) or data.get("error"):
            err = data.get("error") if isinstance(data, dict) else "bad_payload"
            logger.warning("session_roundup_body_map_preview_failed pr=%s err=%s", pr_number, core.one_line(err, 200))
            why.append(MAP_OFF if err == "disabled" else MAP_LOOKUP_FAILED)
            return None
        return data

    async def _ensure_brief_preview(
        self, pool, roundup_id: str, thread: Dict[str, Any], *, deadline: float, why: List[str],
    ) -> Tuple[Optional[List[str]], bool, Optional[str]]:
        """``(organ ids or None, atlas_unavailable, prior failure reason)``.

        None organs means the preview failed. Stores the pending row, including the file list
        Orion will cite, on the way.
        """
        tid = thread["thread_id"]
        pr = int(thread["pr_number"])
        prior: Optional[str] = None
        try:
            prior = await load_prior_review_reason(pool, tid, roundup_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("session_roundup_review_brief_prior_failed roundup=%s thread=%s err=%s",
                           roundup_id, tid, type(exc).__name__)
        try:
            row = await load_review_brief(pool, roundup_id, tid)
        except Exception as exc:  # noqa: BLE001
            logger.warning("session_roundup_review_brief_load_failed roundup=%s thread=%s err=%s",
                           roundup_id, tid, type(exc).__name__)
            row = None
        if row is not None:
            organs = row.get("prompt_organ_ids")
            shown = list(organs) if isinstance(organs, list) else None
            if shown is None and (roundup_id, tid) in self._map_why:
                why.append(self._map_why[(roundup_id, tid)])
            return shown, bool(row.get("atlas_unavailable")), prior
        preview = await self._fetch_body_map_preview(pr, deadline=deadline, why=why)
        if preview is None:
            organs = None
            body_map: Any = []
            sha = None
            files = None
            atlas_down = False
        else:
            organs = [str(item) for item in (preview.get("organ_ids") or []) if item]
            body_map = preview.get("body_map") or []
            sha = str(preview.get("mapped_head_sha") or "") or None
            raw_files = preview.get("files")
            shown = [str(path) for path in raw_files if str(path or "")] if isinstance(raw_files, list) else []
            if shown:
                files = shown
                atlas_down = bool(preview.get("atlas_unavailable"))
            else:
                # No file list Orion was shown. NULL, so the writer fetches.
                # This is not an atlas failure. Drop organ ids from a map that was
                # not built against a diff. organs None tells Orion the map could
                # not be read, which is not "touches nothing" and not "atlas down."
                files = None
                organs = None
                body_map = []
                atlas_down = False
                why.append(MAP_NO_FILES)
        try:
            await upsert_review_brief_pending(
                pool, turn_id=_new_id(), pr_number=pr, thread_id=tid, roundup_id=roundup_id,
                mapped_head_sha=sha, prompt_body_map=body_map, prompt_organ_ids=organs,
                prompt_files=files, atlas_unavailable=atlas_down,
            )
        except Exception as exc:  # noqa: BLE001 -- the prompt still goes out; the answer path inserts again
            logger.warning("session_roundup_review_brief_upsert_failed roundup=%s thread=%s err=%s",
                           roundup_id, tid, type(exc).__name__)
        if why:
            while len(self._map_why) >= 200:
                self._map_why.pop(next(iter(self._map_why)))
            self._map_why[(roundup_id, tid)] = why[0]
        shown_n = "failed" if organs is None else str(len(organs))
        logger.info(
            "session_roundup_body_map_preview roundup=%s pr=%s organs=%s atlas_unavailable=%s",
            roundup_id, pr, shown_n, atlas_down,
        )
        return organs, atlas_down, prior

    async def _abandon_review_brief(self, pool, roundup_id: str, thread_id: Optional[str] = None) -> None:
        """No brief for this round (or this thread): drop the pending row. Never raises."""
        if not self.review_brief_enabled:
            return
        try:
            await drop_pending_review_brief(pool, roundup_id, thread_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("session_roundup_review_brief_drop_failed roundup=%s thread=%s err=%s",
                           roundup_id, thread_id or "-", type(exc).__name__)

    async def _fail_review_brief(self, pool, roundup_id: str, thread_id: str, reason: str) -> None:
        """A fence was refused: keep the row as failed, with the reason. Never raises."""
        if not self.review_brief_enabled:
            return
        try:
            await fail_pending_review_brief(pool, roundup_id, thread_id, reason)
        except Exception as exc:  # noqa: BLE001
            logger.warning("session_roundup_review_brief_fail_failed roundup=%s thread=%s err=%s",
                           roundup_id, thread_id, type(exc).__name__)

    async def _submit_review_brief(self, pool, *, roundup_id: str, thread: Dict[str, Any],
                                   answer: core.ThreadAnswer, turn: Dict[str, Any],
                                   round_index: int, turn_correlation_id: Optional[str]) -> None:
        """Store the peeled fence on the pending row and submit ``pr.review_brief``. Never fails the round."""
        if not self.review_brief_enabled or answer.unparsed or not thread.get("pr_number"):
            return
        turn_id = str(turn.get("turn_id") or "")
        if not turn_id:
            return
        try:
            row = await load_review_brief(pool, roundup_id, answer.thread_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("session_roundup_review_brief_load_failed roundup=%s thread=%s err=%s",
                           roundup_id, answer.thread_id, type(exc).__name__)
            row = None
        if row and row.get("status") == "written":
            return
        body_map = (row or {}).get("prompt_body_map")
        if body_map is None:
            body_map = []
        organs = (row or {}).get("prompt_organ_ids") if row else None
        sha = (row or {}).get("mapped_head_sha") if row else None
        prompt_files = (row or {}).get("prompt_files") if row else None
        atlas_down = bool((row or {}).get("atlas_unavailable")) if row else False
        fence_error = str(answer.body_change_fence_error or "").strip() or None
        correlation_id = str(turn_correlation_id or _run_correlation_id(roundup_id))
        try:
            await upsert_review_brief_pending(
                pool, turn_id=turn_id, pr_number=int(thread["pr_number"]), thread_id=answer.thread_id,
                roundup_id=roundup_id, mapped_head_sha=sha, prompt_body_map=body_map,
                prompt_organ_ids=organs if isinstance(organs, list) else None,
                prompt_files=prompt_files if isinstance(prompt_files, list) else None,
                atlas_unavailable=atlas_down,
                fence_json=answer.body_change_fence, reason=fence_error,
                round_index=int(round_index),
                correlation_id=correlation_id, occurred_at=self._clock(), update_fence=True,
                update_reason=fence_error is not None,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("session_roundup_review_brief_upsert_failed roundup=%s thread=%s err=%s",
                           roundup_id, answer.thread_id, type(exc).__name__)
            return
        from orion.schemas.durable_run import DurableRunRequestV1
        from orion.schemas.pr_review_brief_run import (
            PR_REVIEW_BRIEF_WORKFLOW, PrReviewBriefRunBriefV1, run_id_for,
        )
        from orion.schemas.resource_admission import ResourceRequirementV1

        no_questions = bool(answer.no_questions or str(answer.text or "").strip() == core.NO_QUESTIONS)
        try:
            request = DurableRunRequestV1(
                run_id=run_id_for(turn_id),
                workflow=PR_REVIEW_BRIEF_WORKFLOW,
                correlation_id=correlation_id,
                brief=PrReviewBriefRunBriefV1(
                    review_brief=PR_REVIEW_BRIEF_WORKFLOW,
                    turn_id=turn_id,
                    pr_number=int(thread["pr_number"]),
                    thread_id=answer.thread_id,
                    roundup_id=roundup_id,
                    round_index=int(round_index),
                    timeout_sec=120.0,
                    no_questions=no_questions,
                ),
                admission=ResourceRequirementV1(
                    resource="llm.route.agent", preferred_lane="agent", priority="background",
                    deadline_at=self._clock() + timedelta(seconds=600),
                ),
            )
            code, body = await self._durable.submit(request.model_dump(mode="json"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("session_roundup_review_brief_submit_failed roundup=%s thread=%s err=%s",
                           roundup_id, answer.thread_id, type(exc).__name__)
            return
        if code == 409 or code < 300:
            logger.info("session_roundup_review_brief_submitted roundup=%s thread=%s pr=%s turn=%s http=%s",
                        roundup_id, answer.thread_id, thread.get("pr_number"), turn_id, code)
            return
        logger.warning("session_roundup_review_brief_submit_failed roundup=%s thread=%s http=%s body=%s",
                       roundup_id, answer.thread_id, code, core.one_line(body, 200))

    async def _submit(self, pool, roundup_id: str, *, map_wait_sec: float = BODY_MAP_WAIT_SEC) -> Dict[str, Any]:
        """Submit the round's one durable run. The prompt is built from what ``mark_round`` stored, plus
        the threads' PR states and this process's budget, so a resubmit after a restart may differ; a 409
        then adopts the run durable-runs already has. Never a retry queue here: durable-runs down is
        simply tried again next tick."""
        from orion.schemas.durable_run import DurableRunRequestV1
        from orion.schemas.resource_admission import ResourceRequirementV1
        from orion.schemas.session_roundup_run import (
            SESSION_ROUNDUP_WORKFLOW, SessionRoundupBriefV1, session_roundup_bucket, session_roundup_session_id,
        )

        threads, cands = await self._round(pool, roundup_id)
        if not cands:
            if threads:   # marked, but no turn of the round is left: nothing to ask Orion
                await release_threads(pool, roundup_id, [t["thread_id"] for t in threads])
            return {"skipped": "round_has_no_turns", "roundup_id": roundup_id}
        nonce = fence_nonce(roundup_id)
        heads: Dict[int, str] = {}   # PR number -> its head commit, read once for the diff and the specs
        cands = await self._with_current_diffs(await self._with_pr_states(cands), heads)
        cands = await self._with_body_change_previews(
            pool, roundup_id, await self._with_current_specs(cands, heads),
            wait_sec=map_wait_sec)
        # Earlier cut-short rounds these threads continue from: the pointer is on the threads' Hub lines, the work
        # on that round's durable run (GET /runs/<id>). Its text comes out of this round's budget.
        # Capped so the threads always keep at least MIN_PROMPT_CHARS (the carry shrinks, never the floor rises).
        carries = await self._carried(pool, roundup_id, [c[0]["thread_id"] for c in cands])
        # The covers line sits outside the carry's own cap: its room comes out of the carry's, not the threads'.
        covers_chars = len(core.carry_covers_line({r: c for r, _, _, c in carries}))
        carry_room = max(0, min(core.CARRY_MAX_CHARS,
                                self.budget_chars - MIN_PROMPT_CHARS - len(core.CARRY_NOTE) - 400 - covers_chars))
        carry_chars = len(core.carried_block([(r, t) for r, t, _, _ in carries], nonce=nonce, max_chars=carry_room,
                                             covers={r: c for r, _, _, c in carries}))
        if carries and not carry_chars and any(str(t or "").strip() for _, t, _, _ in carries):
            # No room left for the notes at all (a small budget, or a very long covers line): they are not in
            # this prompt, and this round's answer ends their pointer. Said, with a count (Orion, #4254 r1 Q6).
            logger.warning("session_roundup_carry_dropped roundup=%s notes=%s from=%s covers_chars=%s budget_chars=%s",
                           roundup_id, len(carries), ",".join(r for r, _, _, _ in carries), covers_chars,
                           self.budget_chars)
        selection = core.select_for_prompt(cands, budget_chars=self.budget_chars - carry_chars, nonce=nonce)
        # Only the carried work of threads this round actually took (first fit may leave some held).
        chosen_ids = set(selection.thread_ids)
        if carry_chars:
            # Carried text shrinks what is left for the threads (Orion's review of #4194, Q2): a line per round, so
            # a round that took fewer threads because of a carry is visible next to session_roundup_left_held.
            logger.info("session_roundup_carry_budget roundup=%s carry_chars=%s budget=%s threads_budget=%s taken=%s "
                        "left_held=%s", roundup_id, carry_chars, self.budget_chars, self.budget_chars - carry_chars,
                        len(selection.thread_ids), len(selection.left_held))
        carried = [(r, t) for r, t, tids, _ in carries if tids & chosen_ids]
        # What each carried note covered (thread, PR, head), for this round's threads only.
        covers = {r: {tid: c.get(tid) or {} for tid in sorted(tids & chosen_ids)} for r, _, tids, c in carries
                  if tids & chosen_ids}
        for r, t, tids, _ in carries:
            if tids & chosen_ids:
                logger.info("session_roundup_resumed roundup=%s from=%s threads=%s chars=%s", roundup_id, r,
                            ",".join(sorted(tids & chosen_ids)), len(t))
        if selection.left_held:
            await release_threads(pool, roundup_id, selection.left_held)
            for tid in selection.left_held:
                await self._abandon_review_brief(pool, roundup_id, tid)
        if not selection.sections:
            return {"skipped": "nothing_fits", "roundup_id": roundup_id}
        sections = dict(selection.sections)
        for c in cands:
            # Orion, PR #6046 r1 Q6: the bounce leaves a line, never the words.
            note = str(c[0].get("privacy_stop_note") or "")
            section = sections.get(c[0]["thread_id"], "")
            if note and note[:120] in section:
                # cut: a tight prompt took the note's middle. The budgets say why (r2 Q2): budget is the number the last
                # session_roundup_budget_shrunk line named, threads_budget is what carried work left of it.
                logger.info("session_thread_review_bounced roundup=%s thread=%s pr=%s review=%s note_chars=%s cut=%s "
                            "budget=%s threads_budget=%s", roundup_id, c[0]["thread_id"], c[0].get("pr_number"),
                            c[0].get("review_number"), len(note), note not in section, self.budget_chars,
                            self.budget_chars - carry_chars)
        heads = _diff_heads(cands)
        requested = any(c[0].get("review_request") for c in cands if c[0]["thread_id"] in chosen_ids)
        self._round_heads[roundup_id] = {tid: heads[tid] for tid in selection.thread_ids if tid in heads}
        titles = "; ".join(core.one_line(c[0].get("title"), 120) for c in cands if c[0]["thread_id"] in selection.thread_ids)
        try:
            bucket = session_roundup_bucket(roundup_id)
            if bucket is None:
                raise ValueError(f"not a round-up id: {roundup_id}")
            request = DurableRunRequestV1(
                run_id=roundup_id, workflow=SESSION_ROUNDUP_WORKFLOW,
                correlation_id=_run_correlation_id(roundup_id),
                brief=SessionRoundupBriefV1(
                    roundup="session_roundup.orion_turn", roundup_id=roundup_id, thread_ids=selection.thread_ids,
                    prompt=core.roundup_prompt(selection.sections, nonce=nonce, work_minutes=self.work_minutes(),
                                               carried=carried, carry_max_chars=carry_room, carry_covers=covers),
                    session_id=session_roundup_session_id(roundup_id), retrieval_query=titles[:1000] or None,
                    timeout_sec=self.orion_timeout_sec,
                ),
                # The deadline bounds one round: a run still waiting or retrying then is failed by
                # durable-runs, and the threads go back to held. Fixed per bucket, so a resubmit is identical.
                # A round Juniper asked for in chat is urgent: the pool may pause a background or system hold for it,
                # never an interactive one (gpu_pool scheduler U1). From the stored turns, so a resubmit matches.
                admission=ResourceRequirementV1(preferred_lane="agent", resource="llm.route.agent",
                                                priority="urgent" if requested else "system",
                                                deadline_at=bucket + timedelta(seconds=self.run_deadline_sec)),
            )
        except Exception as exc:  # noqa: BLE001 -- a brief that cannot be built would jam every tick
            logger.warning("session_roundup_brief_invalid roundup=%s err=%s", roundup_id, str(exc)[:300])
            return await self._fail(pool, roundup_id, f"brief_invalid:{type(exc).__name__}")
        self._round_budget[roundup_id] = self.budget_chars
        try:
            code, body = await self._durable.submit(request.model_dump(mode="json"))
        except Exception as exc:  # noqa: BLE001 -- durable-runs down: the next tick submits again
            logger.warning("session_roundup_submit_failed roundup=%s err=%s", roundup_id, exc)
            self._durable_seen(False, err=exc)
            return {"waiting": roundup_id, "for": "durable_runs"}
        if code == 409:
            # The run already exists (a restart between submit and the read): adopt it.
            try:
                existing = await self._durable.get_run(roundup_id)
            except Exception:  # noqa: BLE001
                existing = None
            if existing is None:
                # Refused as a different request, and the run could not be read: ask again next tick
                # rather than fail a round whose run may be live.
                return {"waiting": roundup_id, "for": "durable_runs:conflict_unread"}
            logger.info("session_roundup_run_adopted roundup=%s", roundup_id)
            code = 202
        if code >= 500:
            logger.warning("session_roundup_submit_error roundup=%s http=%s", roundup_id, code)
            return {"waiting": roundup_id, "for": f"durable_runs:http_{code}"}
        if code >= 400:
            logger.warning("session_roundup_run_refused roundup=%s http=%s body=%s", roundup_id, code, body)
            return await self._fail(pool, roundup_id, f"orion_run_refused:http_{code}")
        logger.info("session_roundup_run_submitted roundup=%s threads=%s", roundup_id, len(selection.sections))
        return await self._poll(pool, roundup_id, resubmit=False)

    async def _poll(self, pool, roundup_id: str, *, resubmit: bool = True) -> Dict[str, Any]:
        """Read the round's durable run. Completed with text: Orion's turn per thread. Anything
        else that is final fails the round."""
        try:
            run = await self._durable.get_run(roundup_id)
        except Exception as exc:  # noqa: BLE001 -- unreachable: ask again next tick
            self._durable_seen(False, err=exc)
            return {"waiting": roundup_id, "for": f"durable_runs:{type(exc).__name__}"}
        await self._durable_up()
        if run is not None:
            try:   # the marquee name and the retry line are extras: never fail the poll
                await self._label_round(pool, roundup_id)
                if str(run.get("status") or "") not in ("completed", "failed", "cancelled", "abandoned"):
                    await self._note_review_retry(pool, roundup_id, run)
            except Exception as exc:  # noqa: BLE001
                logger.warning("session_roundup_poll_extras_failed roundup=%s err=%s", roundup_id, type(exc).__name__)
        if run is None:
            if resubmit:   # marked but never submitted (a restart in between): submit it now
                return await self._submit(pool, roundup_id)
            return {"waiting": roundup_id, "for": "orion_run_not_visible_yet"}
        status = str(run.get("status") or "")
        if status in ("failed", "cancelled", "abandoned"):
            error = core.one_line(run.get("error") or status, 200)
            if error == "workflow_deadline" and run.get("harness_turn_meta"):
                # The deadline came after Orion's turn was attempted: the round's failure, not the body's.
                error = "workflow_deadline_after_turn"
            return await self._fail(pool, roundup_id, f"orion_run_{status}:{error}")
        if status != "completed":
            # durable-runs fails a run at its admission deadline. A run still not ended well past it
            # (paused, or a state Hub does not know) must not keep its threads in `reading`, which
            # would block every later round: Hub stops waiting and holds the threads again.
            overdue = self._overdue_sec(roundup_id)
            if overdue is not None and overdue > 0:
                # Stop the run too: its threads go back to held and are read by a new round, so a run left going
                # would hold an agent seat for a reply Hub never reads (its id is never polled again).
                seat_free = await self._cancel_run(roundup_id)
                result = await self._fail(pool, roundup_id, f"orion_run_overdue:{status or 'unknown'}")
                if not seat_free:
                    # Not confirmed final after the cancel (the cancel failed, or the read after it did): the run
                    # may hold a seat now, or be granted one later, so it is counted until it ends (_check_draining),
                    # whatever its status was before the cancel (Orion, PR #4205 r1 Q1). Set after
                    # _fail, so a failed _fail leaves the threads reading and the round is polled as before.
                    self._draining[roundup_id] = self._clock()
                return result
            return {"waiting": roundup_id, "for": f"orion_run:{status or 'unknown'}"}
        from orion.harness.cut_short import CUT_SHORT_CODES
        from orion.schemas.session_roundup_run import SESSION_ROUNDUP_STEP_KEY

        step = (run.get("harness_steps") or {}).get(SESSION_ROUNDUP_STEP_KEY) or {}
        text = str(step.get("text") or "").strip()
        if not text:
            return await self._fail(pool, roundup_id, "orion_run_completed_empty")
        debug = step.get("debug") or {}
        if step.get("cut_short") or debug.get("harness_grounding_status") in CUT_SHORT_CODES or _CUT_SHORT_RE.match(text):
            # Never posted. Its work stays on this run, and the threads' next round continues from it.
            return await self._fail(pool, roundup_id, CUT_SHORT_REASON, carry_run_id=roundup_id)
        self._retry_noted = {k for k in self._retry_noted if k[0] != roundup_id}   # the round ends here
        return await self._apply(pool, roundup_id, text, model=debug.get("fcc_model_label"),
                                 turn_correlation_id=step.get("turn_correlation_id"))

    async def _asked_threads(self, pool, roundup_id: str) -> set:
        """Threads of the round Juniper asked about in chat: an unread ask turn (``review_request``), or an ask made
        while the round already ran (``_open_in_chat``). Any read error: none (the mark is extra)."""
        try:
            threads, cands = await self._round(pool, roundup_id)
        except Exception:  # noqa: BLE001
            return set()
        ids = {str(t["thread_id"]) for t in threads}
        return {str(c[0]["thread_id"]) for c in cands if c[0].get("review_request")} | (ids & self._open_in_chat)

    async def _note_review_retry(self, pool, roundup_id: str, run: Dict[str, Any]) -> None:
        """durable-runs is trying an asked-for round again after an attempt ended with no answer (a timeout, say).
        Not a failure, so no Hub line would say it: write one, once per (round, attempt), opened in her chat."""
        # Live runs showed `attempt: 0` after a harness-step retry (session-roundup-20261209T0815-r4, 2026-12-09):
        # count the run.retrying events too, so the retry is seen whichever field moves.
        retries = sum(1 for e in run.get("history") or [] if str((e or {}).get("event") or "") == "run.retrying")
        attempt = max(int(run.get("attempt") or 0), retries)
        error = str(run.get("error") or "") or "the try ended with no answer"
        if error.startswith(("listener_wait", "pool_wait")):
            return   # a wait for the body or the pool, not a try that ran (code review)
        if attempt < 1 or (roundup_id, attempt) in self._retry_noted:
            return
        asked = await self._asked_threads(pool, roundup_id)
        if not asked:
            return   # not marked handled: she may still ask while this attempt runs (code review)
        threads, _ = await self._round(pool, roundup_id)
        for thread in threads:
            if str(thread["thread_id"]) not in asked:
                continue
            seen = any(t.get("speaker") == "hub" and (t.get("meta") or {}).get("review_retry_of") == roundup_id
                       and str((t.get("meta") or {}).get("attempt")) == str(attempt)
                       for t in await thread_turns(pool, [str(thread["thread_id"])]))
            if seen:   # written before a restart
                continue
            body = core.review_retry_text(int(thread.get("pr_number") or 0), error, attempt)
            t, turn = await add_hub_line(pool, thread_id=thread["thread_id"], body=body, meta={
                "review_retry_of": roundup_id, "attempt": str(attempt), "reason": error[:300],
                core.OPEN_IN_CHAT_META: True})
            self._push_turn(t, turn)
            self._retry_noted.add((roundup_id, attempt))   # after the write: a failed write is tried next poll
            logger.info("session_review_retry_noted roundup=%s thread=%s attempt=%s error=%s",
                        roundup_id, thread["thread_id"], attempt, core.one_line(error, 120))

    async def _label_round(self, pool, roundup_id: str) -> None:
        """Name the round's PRs on the GPU marquee (runtime activity): its turn's source tag is only the round id."""
        try:
            threads, cands = await self._round(pool, roundup_id)
        except Exception:  # noqa: BLE001 -- a label only
            return
        prs = sorted({int(t["pr_number"]) for t in threads if t.get("pr_number")})
        if not threads:
            return
        asked = any(c[0].get("review_request") for c in cands) or bool(
            {str(t["thread_id"]) for t in threads} & self._open_in_chat)
        what = ("PR " + ", ".join(f"#{p}" for p in prs)) if prs else f"{len(threads)} session thread(s)"
        label = f"Orion reviewing {what}" + (" (Juniper asked)" if asked else "")
        # Every poll, so an ask made after the round started still adds "(Juniper asked)"; a no-op when unchanged.
        get_runtime_activity().set_source_label(f"{SESSION_ROUNDUP_TAG}:{roundup_id}", label)

    async def _cancel_run(self, roundup_id: str) -> bool:
        """Best effort: ask durable-runs to cancel an abandoned round's run. A failure is logged, never raised.
        True only when a read right after the cancel shows the run final (it holds no seat and never will); False
        when that is not confirmed: the cancel failed, the read failed, the run is not final yet, or durable-runs
        says it has no such run (Hub saw it, so that is not proof)."""
        cancel = getattr(self._durable, "cancel", None)
        if cancel is None:
            return True
        try:
            accepted = await cancel(roundup_id)
            logger.info("session_roundup_run_cancelled roundup=%s accepted=%s", roundup_id, bool(accepted))
        except Exception as exc:  # noqa: BLE001 -- the round is failed either way; the run's deadline still ends it
            logger.warning("session_roundup_run_cancel_failed roundup=%s err=%s", roundup_id, type(exc).__name__)
            return False
        try:
            run = await self._durable.get_run(roundup_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("session_roundup_run_cancel_unconfirmed roundup=%s err=%s", roundup_id, type(exc).__name__)
            return False
        return run is not None and str(run.get("status") or "") in _FINAL_RUN_STATUSES

    async def _durable_up(self) -> None:
        """durable-runs answered. When that ends an outage, log its boot (session_roundup_durable_boot): restarted=yes
        when it booted during the outage or its boot id changed, so each durable_back line can be matched to a restart
        or not after the fact (Orion, PR #4268 r3 Q2). Never fails the tick."""
        last_ok = self._durable_last_ok
        down_since = self._durable_seen(True)
        self._durable_last_ok = self._clock()
        if down_since is None or not hasattr(self._durable, "boot"):
            return
        try:
            boot = await self._durable.boot() or {}
        except Exception as exc:  # noqa: BLE001 -- a log line only
            logger.info("session_roundup_durable_boot unknown err=%s", type(exc).__name__)
            return
        boot_id, started_raw = str(boot.get("boot_id") or ""), str(boot.get("started_at") or "")
        try:
            started = datetime.fromisoformat(started_raw.replace("Z", "+00:00")) if started_raw else None
        except ValueError:
            started = None
        if started is not None and started.tzinfo is None:
            started = None
        # Compared with the last answer BEFORE the outage, not its first failed call: a process that crashed and
        # started again before Hub noticed is still a restart. No last answer (Hub started during the outage) and no
        # earlier boot id to compare: unknown, never a guess.
        if started is not None and last_ok is not None and started > last_ok:
            restarted = "yes"
        elif boot_id and self._durable_boot_id and boot_id != self._durable_boot_id:
            restarted = "yes"
        elif started is not None and last_ok is not None:
            restarted = "no"
        else:
            restarted = "unknown"
        logger.info("session_roundup_durable_boot boot_id=%s started_at=%s last_ok=%s down_since=%s restarted=%s",
                    boot_id or "-", started_raw or "-", last_ok.isoformat() if last_ok else "-",
                    down_since.isoformat(), restarted)
        if boot_id:
            self._durable_boot_id = boot_id

    def _durable_seen(self, up: bool, err: Optional[BaseException] = None) -> Optional[datetime]:
        """Track a durable-runs outage. While it lasts no round starts and none advances, so it is logged once
        per bucket after DURABLE_DOWN_WARN_SEC and shown in status() (durable_down_since). The call that first
        failed is logged with its error (session_roundup_durable_unreachable), so a short outage has a cause on
        record (Orion, PR #4134 r2 Q5: two durable_back lines after the deploy had none)."""
        now = self._clock()
        if not up and self._durable_down_since is None:
            logger.info("session_roundup_durable_unreachable err=%s",
                        core.one_line(f"{type(err).__name__}: {err}" if err is not None else "unknown", 300))
        if up:
            if self._durable_down_since is not None:
                logger.info("session_roundup_durable_back down_for_min=%.0f",
                            (now - self._durable_down_since).total_seconds() / 60)
                self._durable_outages = [o for o in self._durable_outages + [(self._durable_down_since, now)]
                                         if (now - o[1]).total_seconds() <= DURABLE_OUTAGES_KEEP_SEC][-DURABLE_OUTAGES_KEEP:]
                count, down_sec = self._durable_flaps(now)
                bucket = core.bucket_start(now, self.interval_sec)
                if count >= DURABLE_FLAP_COUNT and self._durable_flap_warned != bucket:
                    self._durable_flap_warned = bucket
                    logger.warning("session_roundup_durable_flapping outages_1h=%d down_min_1h=%.0f: durable-runs keeps "
                                   "dropping out; each outage delays applying finished rounds and starting new ones",
                                   count, down_sec / 60)
            ended = self._durable_down_since
            self._durable_down_since, self._durable_down_warned = None, None
            return ended
        if self._durable_down_since is None:
            self._durable_down_since = now
        down_sec = (now - self._durable_down_since).total_seconds()
        bucket = core.bucket_start(now, self.interval_sec)
        if down_sec >= DURABLE_DOWN_WARN_SEC and self._durable_down_warned != bucket:
            self._durable_down_warned = bucket
            logger.warning("session_roundup_durable_down since=%s minutes=%.0f: no PR review round starts or "
                           "advances until durable-runs answers", self._durable_down_since.isoformat(), down_sec / 60)

    def _durable_flaps(self, now: datetime) -> Tuple[int, float]:
        """Outages that ended in the last DURABLE_FLAP_WINDOW_SEC: how many, and their summed seconds down."""
        recent = [(s, b) for s, b in self._durable_outages if (now - b).total_seconds() <= DURABLE_FLAP_WINDOW_SEC]
        return len(recent), sum((b - s).total_seconds() for s, b in recent)

    def _overdue_sec(self, roundup_id: str) -> Optional[float]:
        """Seconds past the round's deadline plus grace (negative: not yet). None: id not a bucket."""
        from orion.schemas.session_roundup_run import session_roundup_bucket

        bucket = session_roundup_bucket(roundup_id)
        if bucket is None:
            return None
        return (self._clock() - bucket).total_seconds() - self.run_deadline_sec - OVERDUE_GRACE_SEC

    async def _apply(self, pool, roundup_id: str, text: str, *, model: Optional[str],
                     turn_correlation_id: Optional[str] = None) -> Dict[str, Any]:
        self._round_budget.pop(roundup_id, None)
        # Read, not popped: an apply that raises part-way is applied again next tick with its heads (popped below).
        heads = self._round_heads.get(roundup_id)
        threads, cands = await self._round(pool, roundup_id)
        if not threads:
            self._round_heads.pop(roundup_id, None)
            return {"skipped": "round_already_applied", "roundup_id": roundup_id}
        cands = await self._with_pr_states(cands)
        for i, (thread, new, earlier) in enumerate(cands):
            if thread.get("pr_state") == "merged":
                cands[i] = ({**thread, "first_review": False, "review_number": 0, "post_merge": True},
                            new, earlier)
        # The prompt's order (the parser trusts headings only in that order), then any thread of the
        # round that has no turn left to show.
        ordered = [c[0]["thread_id"] for c in cands]
        ordered += [t["thread_id"] for t in threads if t["thread_id"] not in ordered]
        # A thread of the round with no turn left to show has no candidate: judge it on all its turns.
        phase = {c[0]["thread_id"]: c[0]["answer_phase"] for c in cands}
        missing = [tid for tid in ordered if tid not in phase]
        if missing:
            all_turns = await thread_turns(pool, missing)
            for tid in missing:
                phase[tid] = core.in_answer_phase([t for t in all_turns if t["thread_id"] == tid],
                                                  exclude_roundup=roundup_id)
        try:
            first_ids = [c[0]["thread_id"] for c in cands if c[0].get("first_review")]
            answers = core.parse_roundup_reply(text, ordered, [tid for tid in ordered if phase.get(tid)],
                                               first_review_ids=first_ids)
        except ValueError:
            return await self._fail(pool, roundup_id, "orion_run_completed_empty")
        by_id = {t["thread_id"]: t for t in threads}
        # Threads Hub's backfill opened for a PR merged before Orion read it: one round, findings -> an issue.
        post_merge = {c[0]["thread_id"] for c in cands if core.is_post_merge(list(c[1]) + list(c[2]))}
        # The issue's area label, from the PR's diff file list (simple: Hub code -> area:hub, else area:infra).
        areas = {c[0]["thread_id"]: core.post_merge_area(list(c[1]) + list(c[2])) for c in cands
                 if c[0]["thread_id"] in post_merge}
        diff_ids = {c[0]["thread_id"] for c in cands
                    if c[0].get("pr_number") and core.turns_have_code_diff(list(c[1]) + list(c[2]))}
        rounds_used = {c[0]["thread_id"]: int(c[0].get("question_rounds_used") or 0) for c in cands}
        review_numbers = {c[0]["thread_id"]: int(c[0].get("review_number") or 0) for c in cands}
        requested_ids = {c[0]["thread_id"] for c in cands if c[0].get("review_request")}
        missing_tries = {}
        all_for_tries = await thread_turns(pool, ordered)
        for tid in ordered:
            missing_tries[tid] = len(core.judgment_missing_tries(
                [t for t in all_for_tries if t["thread_id"] == tid]))
        counts = {"asked": 0, "no_questions": 0, "unparsed": 0, "closed": 0, "dropped_question_lines": 0,
                  "pr_comments": 0, "post_merge_issues": 0}
        # Which earlier cut-short round each thread's answer continued from (the recon reads it as resumed).
        resumed = core.carry_pointers(await thread_turns(pool, ordered), ordered, self._clock())
        next_at = core.next_roundup_at(self._clock(), self.interval_sec)
        # The per-round record on each answer (Orion, #4141 r2 Q7; no migration: turn meta is JSONB). The turn row
        # already has roundup_id. head_sha: the PR head this round's diff was cut at (None: no PR, or Hub restarted
        # mid-round and lost it: head_recorded False). run_correlation_id joins gpu_pool_events.turn_correlation_id
        # for the run's own GPU hold only (holder durable-runs:<roundup id>); no model call of the turn carries it.
        # turn_correlation_id is the answering turn's own id (durable-runs harness_step_correlation_id, fresh per
        # attempt): it joins harness_turn_trace.correlation_id (served model, timings) and the turn's model-call
        # rows in gpu_pool_events (Orion, #4254 r1 Q4). None when durable-runs did not send it.
        record = {"run_correlation_id": _run_correlation_id(roundup_id), "turn_correlation_id": turn_correlation_id,
                  "round_threads": [a.thread_id for a in answers], "head_recorded": heads is not None}
        for answer in answers:
            meta: Dict[str, Any] = {"model": model} if model else {}
            meta.update(record, head_sha=((heads or {}).get(answer.thread_id) or {}).get("head"))
            if answer.thread_id in requested_ids:
                meta[core.REVIEW_REQUEST_META] = True
            if answer.thread_id in requested_ids or answer.thread_id in self._open_in_chat:
                meta[core.OPEN_IN_CHAT_META] = True   # Hub chat opens this answer where Juniper asked
                self._open_in_chat.discard(answer.thread_id)
            if resumed.get(answer.thread_id):
                meta["resumed_from"] = resumed[answer.thread_id]
            if answer.normalized:
                # Hub changed the reply's shape before reading it, or refused to (PR #4855 r2 Q3/Q4).
                meta["reply_normalized"] = answer.normalized
            thread_now = next((c[0] for c in cands if c[0]["thread_id"] == answer.thread_id), {})
            prior_turns = [t for t in all_for_tries if t["thread_id"] == answer.thread_id]
            # A later bare NO QUESTIONS is not posted again, and it is not a review.
            repeat_no_questions = (answer.no_questions and not answer.has_judgment
                                   and not answer.judgment_missing and not answer.closing
                                   and not answer.unparsed
                                   and core.no_questions_already_posted(prior_turns))
            if (review_numbers.get(answer.thread_id) and thread_now.get("pr_number")
                    and not thread_now.get("post_merge") and thread_now.get("pr_state") != "merged"
                    and not repeat_no_questions):
                meta[core.REVIEW_NUMBER_META] = review_numbers[answer.thread_id]
            if answer.has_judgment:
                meta["has_judgment"] = True
                meta["judgment_words"] = answer.judgment_words
            if (answer.judgment_missing and not answer.closing and not answer.unparsed
                    and missing_tries.get(answer.thread_id, 0) + 1 < core.MAX_JUDGMENT_TRIES):
                meta["judgment_missing_what"] = answer.judgment_missing_what
                if answer.no_questions:
                    meta["no_questions"] = True
                thread, turn, hub, created = await requeue_judgment_missing(
                    pool, thread_id=answer.thread_id, roundup_id=roundup_id, body=answer.text, meta=meta,
                    text=("[Hub] Review 1/3 needs both judgment headings, each with words under it:\n"
                          f"{core.JUDGMENT_MEANS}\n{core.JUDGMENT_APPROVE}\n"
                          "Hub kept this try on the thread and will read it again. Missing: "
                          f"{answer.judgment_missing_what or 'a heading'}. {core.KEPT_TRY_MAY_BE_POSTED}"))
                counts["unparsed"] += 1
                if created and turn is not None:
                    self._push_turn(thread, turn)
                if hub is not None:
                    self._push_turn(thread, hub)
                logger.info("session_thread_judgment_missing thread=%s roundup=%s tries=%s",
                            answer.thread_id, roundup_id, missing_tries.get(answer.thread_id, 0) + 1)
                continue
            if answer.judgment_missing:
                meta[core.JUDGMENT_MISSING_META] = True
                meta["judgment_missing_what"] = answer.judgment_missing_what
            if answer.unparsed and (not answer.closing or answer.shared):
                # A parse accident is not Orion asking: keep the words, send them nowhere, read again. A
                # reply shared by several threads holds the others' sections (and session text Orion quoted
                # in them): it is NOT stored on this thread, only on the round's durable run.
                # An unparsed turn writes no brief. A fence that did not parse keeps a failed row.
                if answer.thread_id in diff_ids:
                    if answer.body_change_fence_error:
                        await self._fail_review_brief(
                            pool, roundup_id, answer.thread_id, answer.body_change_fence_error)
                    else:
                        await self._abandon_review_brief(pool, roundup_id, answer.thread_id)
                kept = not answer.shared
                thread, turn, hub, created = await requeue_unparsed(
                    pool, thread_id=answer.thread_id, roundup_id=roundup_id, body=answer.text if kept else None,
                    meta=meta, reason=UNPARSED_REASON,
                    text_for=lambda n, kept=kept: core.unparsed_text(failures=n, next_at=next_at, tz_name=self.tz_name,
                                                                     kept=kept, roundup_id=roundup_id))
                counts["unparsed"] += 1
                if created and turn is not None:
                    self._push_turn(thread, turn)
                if hub is not None:
                    self._push_turn(thread, hub)
                logger.info("session_thread_reply_unparsed thread=%s roundup=%s failures=%s status=%s stored=%s "
                            "unwrap=%s", answer.thread_id, roundup_id, thread.get("roundup_failures"),
                            thread.get("status"), kept, answer.normalized or "-")
                continue
            if answer.unparsed:
                meta["unparsed"] = True
                if answer.thread_id in diff_ids:
                    if answer.body_change_fence_error:
                        await self._fail_review_brief(
                            pool, roundup_id, answer.thread_id, answer.body_change_fence_error)
                    else:
                        await self._abandon_review_brief(pool, roundup_id, answer.thread_id)
            if answer.no_questions:
                meta["no_questions"] = True
            findings = (answer.thread_id in post_merge and not answer.closing and not answer.no_questions
                        and not answer.unparsed)
            if findings:
                # Never handed to a session as questions, never a PR comment: one GitHub issue instead.
                meta.update(closing_note=True, post_merge_findings=True)
                status = core.STATUS_CLOSED
            elif answer.closing:
                meta["closing_note"] = True
                meta["dropped_question_lines"] = answer.dropped_question_lines
                status = core.STATUS_CLOSED
            else:
                status = core.STATUS_NO_QUESTIONS if answer.no_questions else core.STATUS_ASKED
            brief_turn_id = None
            submit_brief = False
            # Decision 12: at most one brief per question round (≤3). A closing note is the
            # answer phase, after those rounds. It does not get a brief.
            if answer.closing:
                if answer.thread_id in diff_ids:
                    if answer.body_change_fence_error:
                        await self._fail_review_brief(
                            pool, roundup_id, answer.thread_id, answer.body_change_fence_error)
                    else:
                        await self._abandon_review_brief(pool, roundup_id, answer.thread_id)
            elif self.review_brief_enabled and answer.thread_id in diff_ids and not answer.unparsed:
                try:
                    existing_brief = await load_review_brief(pool, roundup_id, answer.thread_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("session_roundup_review_brief_load_failed roundup=%s thread=%s err=%s",
                                   roundup_id, answer.thread_id, type(exc).__name__)
                    existing_brief = None
                if not (existing_brief and existing_brief.get("status") == "written"):
                    submit_brief = True
                    brief_turn_id = (existing_brief or {}).get("turn_id") or _new_id()
            if not answer.no_questions and not answer.closing and not answer.unparsed and not findings:
                meta.update(self._pr_fix_due(thread_now, roundup_id))   # stored WITH the review: a restart right after loses nothing
            thread, turn, created = await store_answer(pool, thread_id=answer.thread_id, roundup_id=roundup_id,
                                                       body=answer.text, meta=meta, status=status,
                                                       turn_id=brief_turn_id)
            if answer.closing:
                counts["closed"] += 1
                counts["dropped_question_lines"] += answer.dropped_question_lines
                if answer.dropped_question_lines:
                    logger.info("session_thread_questions_dropped thread=%s roundup=%s lines=%s why=answer_phase",
                                answer.thread_id, roundup_id, answer.dropped_question_lines)
            else:
                counts["unparsed" if answer.unparsed else status] += 1
            if created:
                self._push_turn(thread, turn)
            if submit_brief:
                used = rounds_used.get(answer.thread_id, 0)
                round_index = used if (answer.no_questions or answer.closing) else used + 1
                await self._submit_review_brief(
                    pool, roundup_id=roundup_id, thread=thread, answer=answer, turn=turn,
                    round_index=round_index, turn_correlation_id=turn_correlation_id)
            if findings:
                if await self._file_findings(pool, by_id[answer.thread_id], turn, answer, area=areas.get(answer.thread_id, "area:infra")):
                    counts["post_merge_issues"] += 1
                continue
            if await self._comment(pool, by_id[answer.thread_id], turn, answer):
                counts["pr_comments"] += 1
            if not answer.no_questions and not answer.closing and not answer.unparsed:
                if await self._start_pr_fix(pool, thread=thread_now, turn_id=turn["turn_id"], review_text=answer.text,
                                            roundup_id=roundup_id):
                    counts["orion_pr_fixes"] = counts.get("orion_pr_fixes", 0) + 1
        logger.info("session_roundup_applied roundup=%s %s", roundup_id, counts)
        self._round_heads.pop(roundup_id, None)
        return {"applied": roundup_id, **counts}

    # --- Orion fixes their own pull request (orion_pr_fix.orion_turn) ----------------------------------------
    #
    # The whole life of one fix turn is one record on Orion's review turn, ``meta.orion_pr_fix``, so a Hub restart loses
    # nothing and Orion can read what became of it. ``state``: ``due`` (could not start yet, tried again next tick),
    # ``running``, ``ended``, or ``not_started`` (with ``reason``). An ended one holds the pull request's head before
    # and after: a pushed commit is what proves a fix, not the words of the summary (Orion, PR #6041 r1 Q2).
    # At most core.MAX_QUESTION_ROUNDS_PER_THREAD fix turns a pull request (plus one per review Juniper asks for in
    # chat): each needs a round of questions, and past the last round Orion's answer is a closing note.

    async def _keep_pr_fix(self, pool, turn_id: str, record: Dict[str, Any]) -> None:
        await set_pr_fix(pool, turn_id, {**record, "at": self._clock().isoformat()})
        logger.info("session_roundup_orion_pr_fix turn=%s state=%s reason=%s run=%s pushed=%s", turn_id,
                    record.get("state"), record.get("reason"), record.get("run_id"), record.get("pushed"))

    def _pr_fix_due(self, thread: Mapping[str, Any], roundup_id: str) -> Dict[str, Any]:
        """The first record, for a review with questions on a pull request that is Orion's or whose author Hub does not
        know yet. {} when it is someone else's, or when this Hub cannot read authors at all."""
        if (not thread.get("pr_number") or getattr(self._commenter, "pr_meta", None) is None
                or (thread.get("pr_author") and not core.is_orion_authored_pr(thread))):
            return {}
        return {"orion_pr_fix": {"state": "due", "reason": "review_stored", "tries": 0, "roundup_id": roundup_id,
                                 "at": self._clock().isoformat()}}

    async def _start_pr_fix(self, pool, *, thread: Dict[str, Any], turn_id: str, review_text: str, roundup_id: str,
                            prior: Optional[Mapping[str, Any]] = None) -> Optional[str]:
        """Start Orion's fix turn for a review with questions on Orion's own pull request, or record why it did not
        start. ``prior``: the record of the try before. Returns the run id once durable-runs has it.
        Never raises: the review is stored already."""
        try:
            return await self._start_pr_fix_or_say_why(pool, thread=thread, turn_id=turn_id, review_text=review_text,
                                                       roundup_id=roundup_id, prior=prior or {})
        except Exception as exc:  # noqa: BLE001 -- a store failure: the record as it stood is read again next tick
            logger.warning("session_roundup_orion_pr_fix_start_failed turn=%s err=%s", turn_id, type(exc).__name__)
            return None

    async def _start_pr_fix_or_say_why(self, pool, *, thread, turn_id, review_text, roundup_id, prior) -> Optional[str]:
        from orion.schemas.orion_pr_fix_run import orion_pr_fix_run_id

        pr_meta = getattr(self._commenter, "pr_meta", None)
        if not thread.get("pr_number") or pr_meta is None:
            return None
        pr_number, tries = int(thread["pr_number"]), int(prior.get("tries") or 0)
        if thread.get("pr_author") and not core.is_orion_authored_pr(thread):
            return None   # someone else's: no record

        async def not_started(reason: str, *, again: bool = False) -> None:
            state = "due" if again and tries + 1 < PR_FIX_START_TRIES else "not_started"
            await self._keep_pr_fix(pool, turn_id, {"state": state, "reason": reason, "tries": tries + 1,
                                                    "roundup_id": roundup_id})

        if not thread.get("pr_author"):   # GitHub did not answer when the round was read: ask once more
            state, author, head_branch = await pr_meta(pr_number)
            thread = {**thread, "pr_state": state, "pr_author": author, "head_branch": head_branch}
        if not thread.get("pr_author"):
            # Nobody else picks up a pull request of Orion's, so "cannot tell whose it is" is written down, never dropped.
            return await not_started("author_unread", again=self.orion_pr_fix_enabled)
        if not core.is_orion_authored_pr(thread):
            return await not_started("not_orions_pull_request")
        if not self.orion_pr_fix_enabled:
            return await not_started("switched_off")
        if thread.get("pr_state") in core.PR_NOT_OPEN_STATES:
            return await not_started(f"pull_request_{thread['pr_state']}")
        # The branch GitHub says the pull request comes from, never the name a session put on the thread.
        if not thread.get("head_branch"):
            return await not_started("no_branch")
        thread = {**thread, "branch": thread["head_branch"]}
        run_id = orion_pr_fix_run_id(pr_number, roundup_id)
        running = [o for o in await open_pr_fixes(pool)
                   if o["fix"].get("state") == "running" and o["fix"].get("run_id") != run_id]
        if any(o["pr_number"] == pr_number for o in running):   # never two writers on one branch; its end brings a review
            return await not_started("another_fix_running")
        # Every fix turn has its own folder, but all share one git clone and nothing in code holds a turn to its folder. So
        # one runs at a time, and none starts while a lost one may still be writing (Orion, PR #6041 r2 Q3). A wait, not a
        # failed start: it costs no try.
        writer_until = await pr_fix_writer_until(pool, self._clock())
        if running or writer_until:
            await self._keep_pr_fix(pool, turn_id, {
                "state": "due", "reason": "lost_turn_may_still_write" if writer_until else "checkout_busy", "tries": tries,
                "roundup_id": roundup_id, "head_before": prior.get("head_before"),
                "waits_until": writer_until.isoformat() if writer_until else None})
            return None
        # Of the first try: a submit that timed out may have started a run that has pushed since. Unread, no push could
        # ever be proven, so the turn waits for GitHub (r2 Q1).
        head_before = prior.get("head_before") or await self._head_now(pr_number)
        if not head_before:
            return await not_started("head_unread", again=True)
        record = {"state": "running", "run_id": run_id, "roundup_id": roundup_id, "tries": tries + 1,
                  "started_at": self._clock().isoformat(), "branch": thread["branch"],
                  "head_before": head_before}
        # Marked BEFORE the submit, like a round: a restart in between finds the id and submits that same id again.
        await self._keep_pr_fix(pool, turn_id, record)
        try:
            code, _ = await self._durable.submit(self._pr_fix_request(
                run_id, thread=thread, review_text=review_text, roundup_id=roundup_id, head_before=record["head_before"]))
        except Exception as exc:  # noqa: BLE001 -- unreachable, a timeout, or a brief that does not validate
            code = f"{type(exc).__name__}"
        if code in (200, 201, 202, 409):
            return run_id
        if isinstance(code, int) and 400 <= code < 500 and code not in (408, 429):
            return await not_started(f"submit_refused:http_{code}")
        # Not known whether durable-runs took it: the record stays running, and the next tick asks for the run by its id.
        logger.warning("session_roundup_orion_pr_fix_submit_unanswered run=%s got=%s", run_id, code)
        return None

    def _pr_fix_request(self, run_id: str, *, thread: Dict[str, Any], review_text: str, roundup_id: str,
                        head_before: Optional[str]) -> Dict[str, Any]:
        from orion.schemas.durable_run import DurableRunRequestV1
        from orion.schemas.orion_pr_fix_run import (
            ORION_PR_FIX_WORKFLOW, OrionPrFixBriefV1, orion_pr_fix_session_id,
        )
        from orion.schemas.resource_admission import ResourceRequirementV1

        pr_number = int(thread["pr_number"])
        return DurableRunRequestV1(
            run_id=run_id,
            workflow=ORION_PR_FIX_WORKFLOW,
            correlation_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"orion:orion_pr_fix:{run_id}")),
            brief=OrionPrFixBriefV1(
                pr_fix=ORION_PR_FIX_WORKFLOW, run_id=run_id, thread_id=str(thread["thread_id"]), pr_number=pr_number,
                branch=str(thread["branch"]).strip(), head_before=head_before,
                prompt=core.orion_pr_fix_prompt(thread=thread, review_text=review_text, roundup_id=roundup_id,
                                                work_minutes=self.work_minutes()),
                session_id=orion_pr_fix_session_id(run_id),
                retrieval_query=f"PR #{pr_number} {core.one_line(thread.get('title'), 120)}",
                timeout_sec=self.orion_timeout_sec),
            admission=ResourceRequirementV1(
                preferred_lane="agent", resource="llm.route.agent", priority="system",
                deadline_at=self._clock() + timedelta(seconds=self.run_deadline_sec)),
        ).model_dump(mode="json")

    async def _advance_pr_fixes(self, pool) -> List[Dict[str, Any]]:
        """Try the fix turns that could not start again, and read the running ones. One failure never blocks another."""
        try:
            rows = await open_pr_fixes(pool)
        except Exception as exc:  # noqa: BLE001 -- the round-up itself still runs
            logger.warning("session_roundup_orion_pr_fix_read_failed err=%s", type(exc).__name__)
            return []
        out: List[Dict[str, Any]] = []
        for row in rows:
            try:
                if row["fix"].get("state") == "due":
                    started = await self._restart_pr_fix(pool, row)
                    out.append({"orion_pr_fix": started or row["turn_id"], "status": "started" if started else "not_started"})
                else:
                    out.append(await self._poll_pr_fix(pool, row))
            except Exception as exc:  # noqa: BLE001
                logger.warning("session_roundup_orion_pr_fix_step_failed turn=%s err=%s", row["turn_id"], type(exc).__name__)
                out.append({"orion_pr_fix": row["turn_id"], "status": f"error:{type(exc).__name__}"})
        return out

    async def _restart_pr_fix(self, pool, row: Dict[str, Any]) -> Optional[str]:
        if row["superseded"]:   # it waited, and Orion read the pull request again: the newer review decides
            await self._keep_pr_fix(pool, row["turn_id"], {**row["fix"], "state": "not_started", "reason": "newer_review"})
            return None
        # No pr_author: GitHub is asked again, so a pull request merged in the meantime gets no fix turn.
        return await self._start_pr_fix(pool, thread={k: row[k] for k in ("thread_id", "title", "branch", "pr_number")},
                                        turn_id=row["turn_id"], review_text=row["body"], roundup_id=row["roundup_id"],
                                        prior=row["fix"])

    async def _poll_pr_fix(self, pool, row: Dict[str, Any]) -> Dict[str, Any]:
        """Read one running fix turn (one whose submit got no answer counts as running). At its end: Hub compares the pull request's head with the one before the turn, the
        summary (or the failure) goes on the thread, which holds it for Orion's next review, and on the pull request."""
        from orion.harness.cut_short import CUT_SHORT_CODES
        from orion.schemas.orion_pr_fix_run import ORION_PR_FIX_LOST_ERROR, ORION_PR_FIX_STEP_KEY

        fix, run_id, pr_number = row["fix"], str(row["fix"]["run_id"]), int(row["pr_number"])
        try:
            run = await self._durable.get_run(run_id)
        except Exception as exc:  # noqa: BLE001 -- unreachable: ask again next tick
            return {"orion_pr_fix": run_id, "waiting": type(exc).__name__}
        if run is None:   # marked but never taken (a restart or a failed submit in between): the same id again
            if int(fix.get("tries") or 0) >= PR_FIX_START_TRIES:
                await self._keep_pr_fix(pool, row["turn_id"], {**fix, "state": "not_started", "reason": "submit_never_taken"})
                return {"orion_pr_fix": run_id, "status": "not_started"}
            started = await self._restart_pr_fix(pool, row)
            return {"orion_pr_fix": run_id, "status": "resubmitted" if started else "not_started"}
        status = str(run.get("status") or "")
        if status not in _FINAL_RUN_STATUSES:
            age = (self._clock() - datetime.fromisoformat(fix["started_at"])).total_seconds()
            if age <= self.run_deadline_sec + OVERDUE_GRACE_SEC or not await self._cancel_run(run_id):
                return {"orion_pr_fix": run_id, "status": status or "running"}
            status = "overdue"   # durable-runs ends a run at its deadline; this one it did not
        # GET /runs/{id} gives a harness run's text under harness_steps (admission_runtime.status), as for a round.
        step = (run.get("harness_steps") or {}).get(ORION_PR_FIX_STEP_KEY) or {}
        text = str(step.get("text") or "").strip() if status == "completed" else ""
        if text and (step.get("cut_short") or (step.get("debug") or {}).get("harness_grounding_status") in CUT_SHORT_CODES
                     or _CUT_SHORT_RE.match(text)):
            status, text = "cut_short", ""   # as for a round: unfinished words are never posted as an answer
            run = {**run, "error": "Orion ran out of time before the summary was finished"}
        before, after = fix.get("head_before"), await self._head_now(pr_number) or None
        pushed = before != after if before and after else None
        error = None if status == "completed" else core.one_line(run.get("error") or status, 200)
        body = core.orion_pr_fix_comment_body(run_id=run_id, reply_text=text, status=status, error=error,
                                              head_before=before, head_after=after)
        ended = {**fix, "state": "ended", "status": status, "error": error, "summary": bool(text),
                 "head_after": after, "pushed": pushed, "turn_correlation_id": step.get("turn_correlation_id")}
        never_ran = bool(run.get("history")) and core.run_not_started({**run, "status": "waiting_resource", "lease": None})
        if (status in ("cancelled", "overdue") and not never_ran) or str(run.get("error") or "").startswith(ORION_PR_FIX_LOST_ERROR):
            # Nobody read that turn's end, so its harness may still be writing. It was sent before now, so it is over by then.
            ended["writer_until"] = (self._clock() + timedelta(seconds=self.orion_timeout_sec)).isoformat()
        if status != "cancelled":   # someone stopped it on purpose: held again, it would start the next fix turn
            try:
                await self.intake(thread_id=row["thread_id"], session_id=PR_FIX_SESSION_ID,
                                  session_name="Orion PR self-fix turn", branch=fix.get("branch") or row["branch"], pr_number=pr_number,
                                  title=row["title"], body=body)
            except IntakeRefused as exc:   # a cap: the comment below still says how it ended
                ended["not_held_again"] = str(exc)[:200]
        await self._keep_pr_fix(pool, row["turn_id"], ended)   # before the comment, so it is never posted twice
        if self.pr_comments and self._commenter is not None:
            receipt: Dict[str, Any] = {}
            url = await self._commenter.post(pr_number, body, branch=fix.get("branch") or row["branch"], receipt=receipt)
            receipt.pop("posted_text", None)
            await self._keep_pr_fix(pool, row["turn_id"], {**ended, "comment_url": url, "comment_receipt": receipt or None})
        return {"orion_pr_fix": run_id, "status": status, "pushed": pushed}

    async def _keep_receipt(self, pool, turn: Dict[str, Any], receipt: Dict[str, Any]) -> None:
        """Never fails the caller: what was posted, and its URL, must not be lost to a missing receipt. An empty
        receipt is written only over an older one: a retry that posted clears the reason the first try failed."""
        try:
            if receipt or (turn.get("meta") or {}).get("public_receipt"):
                await set_public_receipt(pool, turn["turn_id"], receipt)
        except Exception as exc:  # noqa: BLE001
            logger.warning("session_thread_receipt_not_kept turn=%s err=%s", turn["turn_id"], type(exc).__name__)

    async def _comment(self, pool, thread: Dict[str, Any], turn: Dict[str, Any], answer: core.ThreadAnswer) -> bool:
        """One PR comment for parsed questions, or for a no-questions answer. Never fails the round.

        A closing note stays off the pull request: it can still hold question lines Orion wrote
        after the last question round. An unparsed reply stays off it too."""
        if (not self.pr_comments or self._commenter is None or not thread.get("pr_number")
                or answer.unparsed or answer.closing or turn.get("pr_comment_url")):
            return False
        meta = turn.get("meta") or {}
        review_number = meta.get(core.REVIEW_NUMBER_META)
        prior = await thread_turns(pool, [thread["thread_id"]])
        gap_lines = []
        for earlier in prior:
            if earlier.get("speaker") != core.SPEAKER_ORION or earlier.get("turn_id") == turn.get("turn_id"):
                continue
            em = earlier.get("meta") or {}
            n = em.get(core.REVIEW_NUMBER_META)
            if not n or earlier.get("pr_comment_url") or em.get("requeued") or em.get("closing_note"):
                continue
            # A later bare NO QUESTIONS that Hub chose not to post is not a failed post.
            if (em.get("no_questions") and not em.get("has_judgment") and not em.get("judgment_missing")
                    and not em.get("public_receipt")
                    and core.no_questions_already_posted(prior, except_turn_id=earlier.get("turn_id"))):
                continue
            gap_lines.append(core.unposted_review_line(int(n), em.get("public_receipt")))
        if answer.no_questions:
            if (not answer.has_judgment and not answer.judgment_missing
                    and core.no_questions_already_posted(prior, except_turn_id=turn.get("turn_id"))):
                logger.info("session_thread_pr_comment_skipped thread=%s pr=%s why=no_questions_already_posted",
                            thread["thread_id"], thread["pr_number"])
                return False
            body = core.pr_no_questions_comment_body(
                thread_id=thread["thread_id"], head_sha=meta.get("head_sha"),
                review_number=review_number, judgment=answer.text,
                has_judgment=answer.has_judgment, judgment_missing=answer.judgment_missing,
                gap_lines=gap_lines)
        else:
            questions = core.comment_questions(answer.text)
            if not questions:
                return False
            body = core.pr_comment_body(thread_id=thread["thread_id"], questions=questions,
                                        review_number=review_number, has_judgment=answer.has_judgment,
                                        judgment_missing=answer.judgment_missing, gap_lines=gap_lines)
        try:
            receipt: Dict[str, Any] = {}
            url = await self._commenter.post(
                int(thread["pr_number"]), body, branch=thread.get("branch"), receipt=receipt)
            # Keep the public copy the commenter already checked. Never fall back to the
            # pre-check body: a privacy stop must not store unredacted words as posted_text.
            if review_number != 1:
                receipt.pop("posted_text", None)
            elif not (url or receipt.get("maybe_posted")):
                receipt.pop("posted_text", None)
            if url:
                await set_pr_comment_url(pool, turn["turn_id"], url)
            await self._keep_receipt(pool, turn, receipt)
            if not url:
                now = {**turn, "meta": {**meta, "public_receipt": receipt}}
                if core.withheld_draft(now):
                    after = [now if t["turn_id"] == turn["turn_id"] else t for t in prior]
                    logger.warning("session_thread_review_withheld thread=%s pr=%s review=%s why=%s refunded=%s",
                                   thread["thread_id"], thread["pr_number"], review_number, receipt.get("not_posted"),
                                   any(t is now for t in core.refunded_drafts(after)))
                return False
            logger.info("session_thread_pr_comment thread=%s pr=%s kind=%s url=%s",
                        thread["thread_id"], thread["pr_number"],
                        "no_questions" if answer.no_questions else "questions", url)
            return True
        except Exception as exc:  # noqa: BLE001 -- the turn is stored; a comment is extra
            logger.warning("session_thread_pr_comment_error thread=%s err=%s", thread["thread_id"], exc)
            return False

    async def _head_now(self, number: int) -> str:
        """The pull request's head commit on GitHub, or '' when Hub cannot read it."""
        reader = self._diff_reader
        if reader is None or getattr(reader, "ready", lambda: None)() is not None:
            return ""
        try:
            async with reader.client() as client:
                return str(await reader.head_sha(client, int(number)) or "")
        except Exception as exc:  # noqa: BLE001 -- unknown is an answer here: the try stays off the public page
            logger.warning("session_thread_salvage_head_unread pr=%s err=%s", number, type(exc).__name__)
            return ""

    async def _salvage_missing_judgments(self, pool, threads: Sequence[Dict[str, Any]]) -> None:
        """If later dead runs would fail a thread that holds only a missing-judgment try, take that try as review 1/3.

        The session always gets it. The public page gets it only when the pull request still stands at the commit the
        try was written against (Orion, PR #5984 r3 Q2). The turn keeps ``meta.judgment_salvaged``, and Hub writes a
        line on the thread, so Orion can read what was done with their words."""
        for thread in threads:
            if thread.get("status") != core.STATUS_FAILED or not thread.get("pr_number"):
                continue
            try:
                await self._salvage_one(pool, thread)
            except Exception as exc:  # noqa: BLE001 -- the round already ended; the other threads still get their turn
                logger.warning("session_thread_judgment_salvage_failed thread=%s err=%s: %s", thread["thread_id"],
                               type(exc).__name__, core.one_line(str(exc), 200))

    async def _salvage_one(self, pool, thread: Dict[str, Any]) -> None:
        tid = thread["thread_id"]
        turn = core.held_first_review_try(await thread_turns(pool, [tid]))
        if turn is None:
            return
        meta = dict(turn.get("meta") or {})
        meta["requeued"] = False
        try_head, head_now = str(meta.get("head_sha") or ""), await self._head_now(int(thread["pr_number"]))
        stay_off = (core.HEAD_UNKNOWN if not try_head or not head_now
                    else "" if head_now.startswith(try_head) else core.HEAD_MOVED)
        meta[core.JUDGMENT_SALVAGED_META] = {
            "at": self._clock().isoformat(), "why": str(thread.get("status_reason") or "")[:300],
            "try_head": try_head or None, "head_now": head_now[:12] or None}
        if stay_off:
            meta["public_receipt"] = {"not_posted": stay_off}
        no_q = bool(meta.get("no_questions"))
        status = core.STATUS_NO_QUESTIONS if no_q else core.STATUS_ASKED
        if not no_q:
            meta.update(self._pr_fix_due({"pr_number": thread["pr_number"]}, str(turn.get("roundup_id") or "")))
        if not await accept_salvaged_review(pool, thread_id=tid, turn_id=turn["turn_id"], meta=meta, status=status):
            logger.info("session_thread_judgment_salvage_skipped thread=%s why=thread_no_longer_failed", tid)
            return
        fresh = await get_thread(pool, tid)
        if fresh and not stay_off:
            await self._comment(pool, fresh, {**turn, "meta": meta}, core.ThreadAnswer(
                thread_id=tid, text=str(turn.get("body") or ""), no_questions=no_q, judgment_missing=True,
                has_judgment=bool(meta.get("has_judgment"))))
        kept = next((t for t in await thread_turns(pool, [tid]) if t["turn_id"] == turn["turn_id"]), {**turn, "meta": meta})
        where = core.salvaged_try_place(kept)
        shown, hub = await add_hub_line(
            pool, thread_id=tid, meta={core.JUDGMENT_SALVAGED_META: True},
            body=(f"[Hub] Orion's later runs died, so Hub took Orion's earlier try (turn {turn['turn_id']}) as review 1/3 "
                  f"and gave it to the session. {where}"))
        self._push_turn(shown, hub)
        logger.info("session_thread_judgment_salvaged thread=%s status=%s url=%s stay_off=%s", tid, status,
                    kept.get("pr_comment_url") or "-", stay_off or "-")

    async def _file_findings(self, pool, thread: Dict[str, Any], turn: Dict[str, Any], answer: core.ThreadAnswer,
                             *, area: str = "area:infra") -> bool:
        """Orion's findings on a merged PR as one GitHub issue (once: the URL is kept on the turn). Never fails the round."""
        if (self._commenter is None or not thread.get("pr_number") or (turn.get("meta") or {}).get("post_merge_issue_url")
                or not hasattr(self._commenter, "open_issue")):
            return False
        try:
            title, body = core.post_merge_issue(pr_number=int(thread["pr_number"]), thread_id=thread["thread_id"],
                                                findings=answer.text)
            receipt: Dict[str, Any] = {}
            url = await self._commenter.open_issue(title, body, labels=["follow-up", area], receipt=receipt)
            if url:
                await set_post_merge_issue_url(pool, turn["turn_id"], url)
            await self._keep_receipt(pool, turn, receipt)
            if not url:
                return False
            logger.info("session_thread_post_merge_issue thread=%s pr=%s url=%s", thread["thread_id"],
                        thread["pr_number"], url)
            return True
        except Exception as exc:  # noqa: BLE001 -- the turn is stored; the issue is extra
            logger.warning("session_thread_post_merge_issue_error thread=%s err=%s", thread["thread_id"], exc)
            return False

    async def _fail(self, pool, roundup_id: str, reason: str, *, carry_run_id: Optional[str] = None) -> Dict[str, Any]:
        next_at = core.next_roundup_at(self._clock(), self.interval_sec)
        strike = not core.is_quiet_retry(reason)
        if core.is_outage_failure(reason):
            # durable-runs dropped the run (cancelled, abandoned, hold lost): its outage, not the thread's
            # (Orion, PR #4268 r3 Q5).
            refusal_text_for = lambda n: core.outage_text(reason=reason, next_at=next_at, tz_name=self.tz_name)  # noqa: E731
        else:
            refusal_text_for = lambda n: core.body_refusal_text(reason=reason, next_at=next_at, tz_name=self.tz_name)  # noqa: E731
        if carry_run_id:
            # Out of time, not the thread's fault: no strike (a strike count would end the thread after 3 and leave
            # the message unanswered). The Hub line points the next round at this run; core.recon alerts if the
            # thread still has no answer past its bound.
            strike = False
            refusal_text_for = lambda n: core.cut_short_text(next_at=next_at, tz_name=self.tz_name)  # noqa: E731
        built = self._round_budget.pop(roundup_id, self.budget_chars)
        heads = self._round_heads.pop(roundup_id, None) or {}
        if core.is_sizing_refusal(reason) and built > self.budget_chars:
            # Another round's refusal already cut the budget below what this round was built to: no strike,
            # no second cut. The next round is built to the cut budget.
            strike = False
            budget = self.budget_chars
            refusal_text_for = lambda n: core.sizing_refusal_text(  # noqa: E731
                reason=reason, budget_chars=budget, next_at=next_at, tz_name=self.tz_name)
        elif core.is_sizing_refusal(reason) and self.budget_chars > MIN_PROMPT_CHARS:
            # Hub built a prompt too big for the lane: Hub's sizing, not the thread's. Shrink and retry; a
            # refusal at the floor budget is a strike (Hub cannot shrink further).
            self.budget_chars = core.shrunk_budget(self.budget_chars, reason, floor=MIN_PROMPT_CHARS)
            self._budget_cut_at = self._clock()
            logger.warning("session_roundup_budget_shrunk roundup=%s budget=%s", roundup_id, self.budget_chars)
            strike = False
            budget = self.budget_chars
            refusal_text_for = lambda n: core.sizing_refusal_text(  # noqa: E731
                reason=reason, budget_chars=budget, next_at=next_at, tz_name=self.tz_name)
        meta_extra: Dict[str, Any] = {"carry_run_id": carry_run_id, "carry_heads": heads} if carry_run_id else {}
        asked = await self._asked_threads(pool, roundup_id)
        self._retry_noted = {k for k in self._retry_noted if k[0] != roundup_id}   # the round ends here
        failed = await fail_round(
            pool, roundup_id, reason=reason, strike=strike,
            text_for=lambda n: core.failure_text(reason=reason, failures=n, next_at=next_at, tz_name=self.tz_name),
            refusal_text_for=refusal_text_for,
            # carry_heads: which PR head each thread's cut-short work read, so the next round's carried note says it.
            meta_extra=meta_extra or None, open_in_chat_threads=asked)
        for thread, turn in failed:
            self._push_turn(thread, turn)
        await self._salvage_missing_judgments(pool, [t for t, _ in failed])
        await self._abandon_review_brief(pool, roundup_id)
        logger.warning("session_roundup_failed roundup=%s reason=%s strike=%s lines=%s carry=%s", roundup_id, reason,
                       strike, len(failed), carry_run_id or "-")
        return {"failed": roundup_id, "why": reason, "strike": strike, "threads": len(failed)}

    # -- Hub chat -------------------------------------------------------------------------------

    def _push_turn(self, thread: Dict[str, Any], turn: Dict[str, Any]) -> None:
        created = turn.get("created_at")
        self._push({
            "kind": FRAME_KIND, "thread_id": thread["thread_id"], "turn_id": turn["turn_id"],
            "speaker": turn["speaker"], "text": turn["body"], "title": thread.get("title"),
            "status": thread.get("status"), "session_name": thread.get("session_name") or thread.get("session_id"),
            "pr_number": thread.get("pr_number"), "meta": {k: v for k, v in (turn.get("meta") or {}).items() if k != "spec"},
            "spec_paths": [s.get("path") for s in ((turn.get("meta") or {}).get("spec") or [])],
            "created_at": created.isoformat() if hasattr(created, "isoformat") else created,
        })

    def _push(self, payload: Dict[str, Any]) -> None:
        """Every live chat window sees a session thread (it is not one chat session's)."""
        for connection_id, entry in list((self._connections_provider() or {}).items()):
            queue = entry.get("queue") if isinstance(entry, dict) else None
            if queue is None:
                continue
            try:
                queue.put_nowait(dict(payload))
            except Exception as exc:  # noqa: BLE001
                logger.warning("session_thread_push_failed connection=%s err=%s", connection_id, exc)

    def status(self) -> Dict[str, Any]:
        now = self._clock()
        flaps = self._durable_flaps(now)
        return {"enabled": self.enabled, "interval_sec": self.interval_sec, "pr_comments": self.pr_comments,
                "prompt_max_chars": self.prompt_max_chars, "budget_chars": self.budget_chars,
                "max_concurrent": self.max_concurrent,
                "durable_down_since": self._durable_down_since.isoformat() if self._durable_down_since else None,
                "durable_last_outage": ({"since": self._durable_outages[-1][0].isoformat(),
                                         "back": self._durable_outages[-1][1].isoformat()}
                                        if self._durable_outages else None),
                "durable_outages": [{"since": s.isoformat(), "back": b.isoformat()} for s, b in self._durable_outages
                                    if (now - b).total_seconds() <= DURABLE_OUTAGES_KEEP_SEC],
                "durable_outages_1h": flaps[0],
                "durable_down_min_1h": round(flaps[1] / 60, 1),
                "next_roundup_at": core.next_roundup_at(now, self.interval_sec).isoformat(), "last_tick": self.last_tick,
                "last_claim": self.last_claim,
                "backfill": self._backfill.status() if self._backfill is not None else {"enabled": False},
                "work_minutes": self.work_minutes(), "recon": self.last_recon}
