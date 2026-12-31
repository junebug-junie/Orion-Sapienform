"""In-memory stand-ins for session threads tests: the store (same signatures as the SQL functions in
scripts/session_roundup_loop.py), orion-durable-runs' HTTP API, and the GitHub commenter.

The store fake is checked against the real SQL: tests/test_session_roundup_loop.py runs every
lifecycle test twice, once on this fake and once on Postgres (when a test server is given)."""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

from orion.session_threads import core
from scripts import session_roundup_loop as srl

STORE_FUNCTIONS = ("intake_precheck", "add_message", "recent_threads", "threads_for_pr", "pr_numbers_with_threads", "get_thread", "thread_turns", "threads_with_status",
                   "roundup_exists", "mark_round", "release_threads", "store_answer", "fail_round", "requeue_unparsed",
                   "requeue_judgment_missing", "accept_salvaged_review",
                   "set_pr_comment_url", "set_post_merge_issue_url", "set_public_receipt", "set_pr_fix", "open_pr_fixes", "pr_fix_writer_until", "pending_for", "mark_delivered", "add_hub_line",
                   "load_review_brief", "upsert_review_brief_pending", "drop_pending_review_brief",
                   "load_prior_review_reason", "fail_pending_review_brief")


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now
        self.calls = 0

    def __call__(self) -> datetime:
        self.calls += 1
        return self.now

    def advance(self, **kw) -> None:
        self.now = self.now + timedelta(**kw)

    def to_next_hour(self) -> None:
        self.now = core.next_roundup_at(self.now, 3600) + timedelta(seconds=5)


def _backfill_reason(turns, thread_id):
    first = next((u for u in turns if u["thread_id"] == thread_id and u["speaker"] == "session"), None)
    return (first or {}).get("meta", {}).get("backfill_reason") if first else None


class FakeStore:
    def __init__(self, clock: Callable[[], datetime]) -> None:
        self.clock = clock
        self.threads: Dict[str, Dict[str, Any]] = {}
        self.turns: List[Dict[str, Any]] = []
        self.review_briefs: List[Dict[str, Any]] = []
        self.n = 0
        self.on_read: Callable[[], None] = lambda: None   # runs inside thread_turns (a slow read)

    def install(self, monkeypatch, *extra_modules) -> None:
        # Full-suite tests sometimes purge and reimport ``scripts.*``. That leaves
        # already-imported callers (e.g. ``session_thread_routes.store``) on an older
        # module object than ``session_thread_fakes.srl``. Patching only ``srl`` then
        # leaves route intake on the real ``intake_precheck`` (pool.fetchrow against the
        # dummy ``object()`` pool → AttributeError). Seen on PR #4729 CI.
        # Pass those live module objects as ``extra_modules`` (usually ``routes.store``).
        import sys

        targets: list = []
        for mod in (srl, *extra_modules):
            if mod is not None and mod not in targets:
                targets.append(mod)
        for mod in list(sys.modules.values()):
            if mod is None:
                continue
            if getattr(mod, "__name__", None) == "scripts.session_roundup_loop" and mod not in targets:
                targets.append(mod)
            store_mod = getattr(mod, "store", None)
            if (
                store_mod is not None
                and getattr(store_mod, "__name__", None) == "scripts.session_roundup_loop"
                and store_mod not in targets
            ):
                targets.append(store_mod)
        for target in targets:
            for name in STORE_FUNCTIONS:
                monkeypatch.setattr(target, name, getattr(self, name))

    def _id(self, prefix: str) -> str:
        self.n += 1
        return f"{prefix}{self.n}"

    def _add_turn(self, thread_id, speaker, body, *, session_id=None, roundup_id=None, meta=None, turn_id=None):
        turn = dict(turn_id=turn_id or self._id("u"), seq=max((u["seq"] for u in self.turns), default=0) + 1, thread_id=thread_id, speaker=speaker, body=body,
                    session_id=session_id, roundup_id=roundup_id, delivered_at=None, pr_comment_url=None,
                    meta=copy.deepcopy(meta or {}), created_at=self.clock.now)
        self.turns.append(turn)
        return dict(turn)

    async def add_hub_line(self, pool, *, thread_id, body, meta):
        return dict(self.threads[thread_id]), self._add_turn(thread_id, "hub", body, meta=meta)

    async def intake_precheck(self, pool, *, thread_id, source_ref):
        thread = self.threads.get(thread_id) if thread_id else next(
            (t for t in self.threads.values() if t["source_ref"] == source_ref), None)
        out = {"held_threads": sum(1 for t in self.threads.values() if t["status"] in ("held", "reading")),
               "thread": dict(thread) if thread else None, "unread": 0, "last_digest": None, "answer_phase": False}
        if thread:
            out["answer_phase"] = core.in_answer_phase(
                [u for u in self.turns if u["thread_id"] == thread["thread_id"] and u["speaker"] == "orion"])
            mine = [u for u in self.turns if u["thread_id"] == thread["thread_id"] and u["speaker"] == "session"]
            out.update(unread=sum(1 for u in mine if u["roundup_id"] is None),
                       last_digest=mine[-1]["meta"].get("digest") if mine else None)
        return out

    async def add_message(self, pool, *, thread_id, source_ref, kind, title, session_id, session_name, worktree, branch,
                          pr_number, pr_url, spec_paths, body, meta, receipt, create_only=False):
        if create_only and not thread_id and any(t["source_ref"] == source_ref for t in self.threads.values()):
            return None
        if thread_id:
            thread = self.threads.get(thread_id)
            if thread is None:
                return None
        else:
            thread = next((t for t in self.threads.values() if t["source_ref"] == source_ref), None)
            if thread is None:
                tid = self._id("t")
                thread = self.threads[tid] = dict(
                    thread_id=tid, source_ref=source_ref, kind=kind, pr_number=pr_number, status="held",
                    last_roundup_id=None, created_at=self.clock.now)
            thread.update(title=title, session_id=session_id, session_name=session_name, worktree=worktree,
                          branch=branch, pr_url=pr_url, spec_paths=list(spec_paths))
        thread.update(status="reading" if thread["status"] == "reading" else "held", status_reason=None,
                      roundup_failures=0, updated_at=self.clock.now)
        turn = self._add_turn(thread["thread_id"], "session", body, session_id=session_id, meta=meta)
        hub = self._add_turn(thread["thread_id"], "hub", receipt(thread["thread_id"]), meta={"receipt": True})
        return {"thread": dict(thread), "turn": turn, "receipt": hub}

    async def recent_threads(self, pool, *, hours, limit=100):
        rows = sorted(self.threads.values(), key=lambda t: t["updated_at"], reverse=True)[:limit]
        return [{**t, "turns": sum(1 for u in self.turns if u["thread_id"] == t["thread_id"]),
                 "backfill_reason": _backfill_reason(self.turns, t["thread_id"])} for t in rows]

    async def threads_for_pr(self, pool, pr_number):
        rows = [t for t in self.threads.values() if t.get("source_ref") == f"pr:{int(pr_number)}"]
        return [{**t, "turns": sum(1 for u in self.turns if u["thread_id"] == t["thread_id"]),
                 "backfill_reason": _backfill_reason(self.turns, t["thread_id"])} for t in rows]

    async def pr_numbers_with_threads(self, pool, pr_numbers):
        refs = {f"pr:{int(n)}" for n in pr_numbers}
        return {int(t["pr_number"]) for t in self.threads.values() if t.get("source_ref") in refs and t.get("pr_number")}

    async def get_thread(self, pool, thread_id):
        thread = self.threads.get(thread_id)
        return dict(thread) if thread else None

    async def thread_turns(self, pool, thread_ids):
        out = [copy.deepcopy(u) for u in self.turns if u["thread_id"] in set(thread_ids)]
        self.on_read()
        return out

    async def threads_with_status(self, pool, status):
        rows = [dict(t) for t in self.threads.values() if t["status"] == status]
        return sorted(rows, key=lambda t: (t["updated_at"], t["thread_id"]))

    async def roundup_exists(self, pool, roundup_id):
        return (any(t["last_roundup_id"] == roundup_id for t in self.threads.values())
                or any(u["roundup_id"] == roundup_id for u in self.turns))

    async def mark_round(self, pool, roundup_id, thread_ids, turn_ids):
        for tid in thread_ids:
            if self.threads[tid]["status"] == "held":
                self.threads[tid].update(status="reading", last_roundup_id=roundup_id, updated_at=self.clock.now)
        for u in self.turns:
            if u["turn_id"] in set(turn_ids) and u["roundup_id"] is None:
                u["roundup_id"] = roundup_id

    async def release_threads(self, pool, roundup_id, thread_ids):
        for u in self.turns:
            if u["roundup_id"] == roundup_id and u["speaker"] == "session" and u["thread_id"] in set(thread_ids):
                u["roundup_id"] = None
        for tid in thread_ids:
            t = self.threads[tid]
            if t["last_roundup_id"] == roundup_id and t["status"] == "reading":
                t.update(status="held", last_roundup_id=None, updated_at=self.clock.now)

    async def store_answer(self, pool, *, thread_id, roundup_id, body, meta, status, turn_id=None):
        existing = next((u for u in self.turns if u["thread_id"] == thread_id and u["roundup_id"] == roundup_id
                         and u["speaker"] == "orion"), None)
        created = existing is None
        turn = existing or self._add_turn(thread_id, "orion", body, roundup_id=roundup_id, meta=meta, turn_id=turn_id)
        thread = self.threads[thread_id]
        if thread["status"] == "reading" and thread["last_roundup_id"] == roundup_id:
            unread = any(u["thread_id"] == thread_id and u["speaker"] == "session" and u["roundup_id"] is None
                         for u in self.turns)
            thread.update(status="held" if unread else status, status_reason=None, roundup_failures=0,
                          updated_at=self.clock.now)
        return dict(thread), dict(turn), created

    async def fail_round(self, pool, roundup_id, *, reason, text_for, strike=True, refusal_text_for=None,
                         meta_extra=None, open_in_chat_threads=None):
        out = []
        newest = {}
        for u in self.turns:
            if u["roundup_id"] == roundup_id and u["speaker"] == "session":
                newest[u["thread_id"]] = max(newest.get(u["thread_id"], u["created_at"]), u["created_at"])
                u["roundup_id"] = None
        # The SQL ages against the database's now(); the fake against the real clock as well.
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=core.BODY_REFUSAL_MAX_AGE_SEC)
        for thread in self.threads.values():
            if thread["last_roundup_id"] == roundup_id and thread["status"] == "reading":
                prior = thread.get("status_reason")
                struck = strike or (thread["thread_id"] in newest and newest[thread["thread_id"]] < cutoff)
                n = thread["roundup_failures"] + (1 if struck else 0)
                thread.update(roundup_failures=n, status="failed" if n >= core.MAX_CONSECUTIVE_FAILURES else "held",
                              status_reason=reason[:300], updated_at=self.clock.now)
                asked = thread["thread_id"] in (open_in_chat_threads or ())
                if not struck and core.is_quiet_retry(prior or "") and not meta_extra and not asked:
                    continue
                turn = self._add_turn(thread["thread_id"], "hub", (text_for if struck else (refusal_text_for or text_for))(n),
                                      roundup_id=roundup_id, meta={"roundup_failed": True, "reason": reason[:300],
                                                                   **(meta_extra or {}),
                                                                   **({core.OPEN_IN_CHAT_META: True} if asked else {}),
                                                                   **({} if struck or meta_extra else {"body_refusal": True})})
                out.append((dict(thread), turn))
        return out

    async def requeue_judgment_missing(self, pool, *, thread_id, roundup_id, body, meta, text):
        existing = next((u for u in self.turns if u["thread_id"] == thread_id and u["roundup_id"] == roundup_id
                         and u["speaker"] == "orion"), None)
        created = existing is None
        turn = existing or self._add_turn(thread_id, "orion", body, roundup_id=roundup_id,
                                          meta={**meta, core.JUDGMENT_MISSING_META: True, "requeued": True})
        thread = self.threads[thread_id]
        hub = None
        if thread["status"] == "reading" and thread["last_roundup_id"] == roundup_id:
            thread.update(roundup_failures=0, status="held", status_reason=None, updated_at=self.clock.now)
            for u in self.turns:
                if u["roundup_id"] == roundup_id and u["thread_id"] == thread_id and u["speaker"] == "session":
                    u["roundup_id"] = None
            hub = self._add_turn(thread_id, "hub", text, roundup_id=roundup_id,
                                 meta={core.JUDGMENT_MISSING_META: True})
        return dict(thread), dict(turn), hub, created

    async def requeue_unparsed(self, pool, *, thread_id, roundup_id, body, meta, reason, text_for):
        existing = next((u for u in self.turns if u["thread_id"] == thread_id and u["roundup_id"] == roundup_id
                         and u["speaker"] == "orion"), None)
        created = existing is None and body is not None
        turn = existing if existing is not None or body is None else self._add_turn(
            thread_id, "orion", body, roundup_id=roundup_id, meta={**meta, "unparsed": True, "requeued": True})
        thread = self.threads[thread_id]
        hub = None
        if thread["status"] == "reading" and thread["last_roundup_id"] == roundup_id:
            n = thread["roundup_failures"] + 1
            thread.update(roundup_failures=n, status="failed" if n >= core.MAX_CONSECUTIVE_FAILURES else "held",
                          status_reason=reason[:300], updated_at=self.clock.now)
            for u in self.turns:
                if u["roundup_id"] == roundup_id and u["thread_id"] == thread_id and u["speaker"] == "session":
                    u["roundup_id"] = None
            hub = self._add_turn(thread_id, "hub", text_for(n), roundup_id=roundup_id,
                                 meta={"reply_unparsed": True, "reason": reason[:300],
                                       **({} if body is not None else {"reply_not_stored": True})})
        return dict(thread), (dict(turn) if turn is not None else None), hub, created

    async def set_post_merge_issue_url(self, pool, turn_id, url):
        next(u for u in self.turns if u["turn_id"] == turn_id)["meta"]["post_merge_issue_url"] = url

    async def set_public_receipt(self, pool, turn_id, receipt):
        next(u for u in self.turns if u["turn_id"] == turn_id)["meta"]["public_receipt"] = dict(receipt)

    async def set_pr_fix(self, pool, turn_id, record):
        next(u for u in self.turns if u["turn_id"] == turn_id)["meta"]["orion_pr_fix"] = copy.deepcopy(record)

    async def open_pr_fixes(self, pool):
        return [dict(turn_id=u["turn_id"], body=u["body"], roundup_id=u["roundup_id"], fix=copy.deepcopy(u["meta"]["orion_pr_fix"]),
                     superseded=any(n["speaker"] == "orion" and n["thread_id"] == u["thread_id"] and n["seq"] > u["seq"]
                                    and not any(n["meta"].get(k) for k in ("requeued", "unparsed", "closing_note")) for n in self.turns),
                     **{k: self.threads[u["thread_id"]].get(k) for k in ("thread_id", "title", "branch", "pr_number")})
                for u in self.turns if u["speaker"] == "orion" and (u["meta"].get("orion_pr_fix") or {}).get("state") in ("due", "running")]

    async def pr_fix_writer_until(self, pool, now):
        fixes = [u["meta"].get("orion_pr_fix") or {} for u in self.turns if u["speaker"] == "orion"]
        ends = [datetime.fromisoformat(f["writer_until"]) for f in fixes if f.get("state") == "ended" and f.get("writer_until")]
        return max((e for e in ends if e > now), default=None)

    async def set_pr_comment_url(self, pool, turn_id, url):
        next(u for u in self.turns if u["turn_id"] == turn_id)["pr_comment_url"] = url

    async def accept_salvaged_review(self, pool, *, thread_id, turn_id, meta, status):
        if self.threads[thread_id]["status"] != "failed":
            return False
        turn = next(u for u in self.turns if u["turn_id"] == turn_id)
        turn.update(meta=dict(meta), seq=max(u["seq"] for u in self.turns) + 1)
        self.turns.sort(key=lambda u: u["seq"])
        self.threads[thread_id].update(status=status, status_reason=None, roundup_failures=0,
                                       updated_at=self.clock.now)
        return True

    def _claimable(self, u, session_id):
        if u["speaker"] != "orion" or u["meta"].get("requeued") is True:
            return False
        if u["delivered_at"] is None:
            return True
        meta = u["meta"]
        return (bool(session_id) and "delivered_to" in meta and not meta.get("no_questions")
                and not meta.get("closing_note") and len(meta["delivered_to"]) < srl.MAX_DELIVERIES_PER_TURN
                and session_id not in meta["delivered_to"]
                # The SQL ages against the database's now(); the fake against the real clock as well.
                and u["created_at"] > datetime.now(timezone.utc) - timedelta(seconds=srl.REDELIVERY_MAX_AGE_SEC)
                and not any(r["thread_id"] == u["thread_id"] and r["seq"] > u["seq"] and (
                    r["speaker"] == "session" or (r["speaker"] == "orion" and r["meta"].get("requeued") is not True))
                    for r in self.turns))

    async def pending_for(self, pool, *, session_id="", branch="", limit=20):
        out = []
        for u in self.turns:
            if not self._claimable(u, session_id):
                continue
            h = self.threads[u["thread_id"]]
            mine = bool(session_id) and (h["session_id"] == session_id or any(
                s["thread_id"] == u["thread_id"] and s["speaker"] == "session" and s["session_id"] == session_id
                for s in self.turns))
            if mine or (bool(branch) and h["branch"] == branch):
                out.append({**{k: copy.deepcopy(u[k]) for k in ("turn_id", "thread_id", "body", "meta", "roundup_id",
                                                                "pr_comment_url", "created_at", "delivered_at", "seq")},
                            **{k: h[k] for k in ("title", "branch", "pr_number", "pr_url", "status")},
                            "backfill_reason": _backfill_reason(self.turns, u["thread_id"])})
        out = self._order(out)[:limit]
        for row in out:
            row.pop("seq")
        return out

    async def mark_delivered(self, pool, turn_ids, *, session_id=""):
        n = 0
        for u in self.turns:
            if u["turn_id"] in set(turn_ids) and self._claimable(u, session_id):
                u["delivered_at"] = u["delivered_at"] or self.clock.now
                if session_id:
                    u["meta"]["delivered_to"] = list(u["meta"].get("delivered_to") or []) + [session_id]
                n += 1
        return n

    def _order(self, rows):
        return sorted(rows, key=lambda r: (r["delivered_at"] is not None, r["seq"]))

    async def load_review_brief(self, pool, roundup_id, thread_id):
        rows = [r for r in self.review_briefs if r["roundup_id"] == roundup_id and r["thread_id"] == thread_id]
        if not rows:
            return None
        pending = [r for r in rows if r.get("status") == "pending"]
        return copy.deepcopy(pending[-1] if pending else rows[-1])

    async def upsert_review_brief_pending(self, pool, *, turn_id, pr_number, thread_id, roundup_id,
                                          mapped_head_sha, prompt_body_map, prompt_organ_ids,
                                          prompt_files=None, atlas_unavailable=False,
                                          fence_json=None, reason=None, round_index=None,
                                          correlation_id=None, occurred_at=None, update_fence=False,
                                          update_reason=False):
        row = next((r for r in self.review_briefs if r["turn_id"] == turn_id), None)
        if row is None:
            row = {"turn_id": turn_id, "status": "pending", "fence_json": None, "reason": None,
                   "created_at": self.clock.now}
            self.review_briefs.append(row)
        if row.get("status") != "pending":
            return
        row.update(pr_number=pr_number, thread_id=thread_id, roundup_id=roundup_id,
                   mapped_head_sha=mapped_head_sha, prompt_body_map=copy.deepcopy(prompt_body_map),
                   prompt_organ_ids=copy.deepcopy(prompt_organ_ids),
                   prompt_files=copy.deepcopy(prompt_files),
                   atlas_unavailable=bool(atlas_unavailable))
        if update_fence:
            row.update(fence_json=copy.deepcopy(fence_json), round_index=round_index,
                       correlation_id=correlation_id, occurred_at=occurred_at)
        if update_reason:
            row["reason"] = (str(reason)[:500] if reason else None)
        self.review_briefs[:] = [
            r for r in self.review_briefs
            if not (r.get("roundup_id") == roundup_id and r.get("thread_id") == thread_id
                    and r.get("status") == "pending" and r.get("turn_id") != turn_id)
        ]

    async def load_prior_review_reason(self, pool, thread_id, roundup_id):
        rows = [r for r in self.review_briefs
                if r.get("thread_id") == thread_id and r.get("roundup_id") != roundup_id
                and str(r.get("reason") or "").strip()]
        if not rows:
            return None
        rows.sort(key=lambda r: r.get("created_at") or self.clock.now)
        return str(rows[-1]["reason"])[:300]

    async def fail_pending_review_brief(self, pool, roundup_id, thread_id, reason):
        for row in self.review_briefs:
            if (row.get("roundup_id") == roundup_id and row.get("thread_id") == thread_id
                    and row.get("status") == "pending"):
                row["status"] = "failed"
                row["reason"] = str(reason or "")[:500]

    async def drop_pending_review_brief(self, pool, roundup_id, thread_id=None):
        self.review_briefs[:] = [
            r for r in self.review_briefs
            if not (r["roundup_id"] == roundup_id and r.get("status") == "pending"
                    and (thread_id is None or r["thread_id"] == thread_id))
        ]


class FakeDurable:
    """orion-durable-runs' HTTP API. Each NEW run id takes the next reply: text completes the run,
    an Exception fails it, a dict is the run row as given, ``PENDING`` leaves it running. A second
    submit of a known run id is the same run (as in durable-runs), and is counted."""

    PENDING = object()

    def __init__(self, replies=()):
        self.replies = list(replies)
        self.submits: List[Dict[str, Any]] = []
        self.runs: Dict[str, Dict[str, Any]] = {}
        self.down = False
        self.refuse_with: int = 0
        self.cancels: List[str] = []
        # durable-runs' /health boot (PR #4268 r3 Q2): what the next boot() returns.
        self.boot_info: Optional[Dict[str, Any]] = None
        self.preview_calls: List[int] = []
        self.previews: Dict[int, Any] = {}
        self.preview_exc: Optional[BaseException] = None
        self.brief_submits: List[Dict[str, Any]] = []
        self.fix_submits: List[Any] = []   # orion_pr_fix.orion_turn requests, as durable-runs validates them

    async def body_map_preview(self, pr_number: int):
        self.preview_calls.append(int(pr_number))
        if self.preview_exc is not None:
            raise self.preview_exc
        data = self.previews.get(int(pr_number))
        if data is None:
            return {"files": [], "mapped_head_sha": "", "body_map": [], "organ_ids": [], "error": "preview_unavailable"}
        return data

    async def boot(self):
        if self.down:
            raise RuntimeError("durable runs unreachable")
        return self.boot_info

    async def submit(self, request_json):
        from orion.schemas.durable_run import DurableRunRequestV1

        if self.down:
            raise RuntimeError("durable runs unreachable")
        req = DurableRunRequestV1.model_validate(request_json)
        if req.workflow == "pr.review_brief":
            self.brief_submits.append(req.model_dump(mode="json"))
            if self.refuse_with:
                return self.refuse_with, "refused"
            return 202, "{}"
        if req.workflow == "orion_pr_fix.orion_turn":
            self.fix_submits.append(req)
            if self.refuse_with:
                return self.refuse_with, "refused"
            self.runs.setdefault(req.run_id, {"status": "running"})
            return 202, "{}"
        assert req.workflow == "session_roundup.orion_turn" and req.admission is not None
        self.submits.append(dict(run_id=req.run_id, prompt=req.brief.prompt, thread_ids=list(req.brief.thread_ids),
                                 session_id=req.brief.session_id, deadline_at=req.admission.deadline_at,
                                 resource=req.admission.resource, priority=req.admission.priority,
                                 timeout_sec=req.brief.timeout_sec, json=request_json))
        if self.refuse_with:
            return self.refuse_with, "refused"
        if req.run_id in self.runs:
            return 202, "{}"
        reply = self.replies.pop(0) if self.replies else self.PENDING
        if reply is self.PENDING:
            self.runs[req.run_id] = {"status": "running"}
        elif isinstance(reply, Exception):
            self.runs[req.run_id] = {"status": "failed", "error": str(reply)}
        elif isinstance(reply, dict):
            self.runs[req.run_id] = reply
        else:
            # The step record carries the turn's own id, as durable-runs' harness_step does.
            self.runs[req.run_id] = {"status": "completed", "harness_steps": {"turn": {
                "text": reply, "turn_correlation_id": f"turn-{req.run_id}"}}}
        return 202, "{}"

    async def cancel(self, run_id):
        if self.down:
            raise RuntimeError("durable runs unreachable")
        self.cancels.append(run_id)
        if run_id not in self.runs:
            return False
        self.runs[run_id] = {"status": "cancelled", "error": "cancelled"}
        return True

    def finish(self, run_id, text):
        self.runs[run_id] = {"status": "completed", "harness_steps": {"turn": {"text": text}}}

    async def get_run(self, run_id):
        if self.down:
            raise RuntimeError("durable runs unreachable")
        return self.runs.get(run_id)

    @property
    def new_runs(self) -> List[str]:
        seen: List[str] = []
        for s in self.submits:
            if s["run_id"] not in seen:
                seen.append(s["run_id"])
        return seen


class FakeCommenter:
    def __init__(self, *, fail=False, states=None):
        self.posts: List[tuple] = []
        self.issues: List[tuple] = []
        self.branches: List[Any] = []
        self.fail = fail
        self.receipt: Dict[str, Any] = {}   # what the privacy check reports
        self.states: Dict[int, Any] = dict(states or {})   # pr number -> "open" / "closed" / "merged"
        self.state_reads: List[int] = []

    async def open_issue(self, title, body, *, labels=(), receipt=None):
        if receipt is not None:
            receipt.update(self.receipt)
        self.issues.append((title, body, list(labels)))
        return None if self.fail else f"https://github.com/o/r/issues/{9000 + len(self.issues)}"

    async def pr_state(self, pr_number):
        self.state_reads.append(pr_number)
        return self.states.get(pr_number)

    async def post(self, pr_number, body, *, branch=None, receipt=None):
        if receipt is not None:
            receipt.update(self.receipt)
            if not self.fail or receipt.get("maybe_posted"):
                receipt.setdefault("posted_text", body)
        self.branches.append(branch)
        self.posts.append((pr_number, body))
        if self.fail:
            return None
        return f"https://github.com/o/r/pull/{pr_number}#issuecomment-{len(self.posts)}"
