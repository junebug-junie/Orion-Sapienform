"""Juniper's answer on a consult brief becomes one GitHub issue (``orion/consult/ticket.py`` has the words).

Her answer is saved first, by ``consult_loop.decide`` / ``consult_loop.discuss``, with
``ticket_state = 'waiting'``. Filing comes after and can fail without losing it:

* ``claim`` takes the row for one try, so two clicks or a click and the tick cannot both file.
* A create whose reply was lost may have worked. So any try after the first, and any answer after a
  discussion, looks for an issue that names this consult before it makes one.
* ``finish`` notices an answer that changed during the try (she said yes while the discussion
  ticket was being filed) and leaves the row ``waiting``, so the issue is updated next.
* Hub retries failed tries every 10 minutes, ``AUTO_ATTEMPTS`` for each answer, whether or not consults
  are on. A failure that a retry cannot fix (``TicketError.final``: the token may not file) is not
  retried. The "File the ticket again" button works after that too.

Rows answered before this existed have ``ticket_state`` NULL and are never filed.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from orion.consult import ticket as words

logger = logging.getLogger("orion-hub.consult.ticket")

AUTO_ATTEMPTS = 12
RETRY_AFTER_SEC = 600
# Longer than TRY_TIMEOUT_SEC: a claim this old belongs to a Hub that stopped mid-try.
STALE_CLAIM_SEC = 300
TRY_TIMEOUT_SEC = 120.0
PAGE = 100
MAX_PAGES = 20


class TicketError(RuntimeError):
    """A try that did not file. The message is shown to Juniper, so it is plain words."""

    def __init__(self, message: str, *, status: Optional[int] = None, final: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.final = final  # the same try will fail again until a person changes something


def _refusal(resp: Any) -> TicketError:
    """What GitHub's error answer means for Juniper. 403 is also how GitHub says "slow down"."""
    code = resp.status_code
    limited = code == 429 or (code == 403 and (resp.headers.get("retry-after")
                                               or resp.headers.get("x-ratelimit-remaining") == "0"
                                               or re.search("rate limit|abuse detection", resp.text, re.I)))
    if limited:
        return TicketError(f"GitHub asked Hub to slow down (HTTP {code}); Hub tries again by itself", status=code)
    if 300 <= code < 400:
        return TicketError(f"GitHub says the repo has moved (HTTP {code}), so trying again will not help until "
                           "Hub's repo setting is fixed", status=code, final=True)
    if code in (401, 403, 404):
        return TicketError(f"Hub's GitHub token may not do this (HTTP {code}), so trying again will not help "
                           "until the token is fixed", status=code, final=True)
    if code in (400, 410, 422):
        return TicketError(f"GitHub does not accept this ticket (HTTP {code}), so trying again will not help",
                           status=code, final=True)
    return TicketError(f"GitHub had an error (HTTP {code}); Hub tries again by itself", status=code)


# --- store -------------------------------------------------------------------------------------


async def claim(pool, consult_id: str) -> Optional[Dict[str, Any]]:
    """Take this consult's ticket for one try, or None when there is nothing to do or a try is running."""
    from scripts.consult_loop import _COLUMNS, _row

    rec = await pool.fetchrow(
        "UPDATE orion_consult SET ticket_state = 'filing', ticket_tried_at = clock_timestamp(), "
        "ticket_attempts = ticket_attempts + 1 WHERE consult_id = $1 AND (ticket_state IN ('waiting', 'failed') "
        "OR (ticket_state = 'filing' AND ticket_tried_at < now() - make_interval(secs => $2))) "
        f"RETURNING {_COLUMNS}",
        consult_id, float(STALE_CLAIM_SEC),
    )
    return _row(rec) if rec else None


async def ask_again(pool, consult_id: str) -> Optional[Dict[str, Any]]:
    """The button: a failed ticket waits for a new try. The row, or None when there is no ticket to file.
    Like the automatic retry, only RETRY_AFTER_SEC after the last try: a try whose reply was lost may have
    saved a ticket GitHub does not list yet, and a new try then would file a second one. A row that stays
    'failed' was tried too recently."""
    from scripts.consult_loop import _COLUMNS, _row

    rec = await pool.fetchrow(
        "UPDATE orion_consult SET ticket_state = CASE WHEN ticket_state = 'failed' AND (ticket_tried_at IS NULL "
        "OR ticket_tried_at < now() - make_interval(secs => $2)) THEN 'waiting' ELSE ticket_state END "
        f"WHERE consult_id = $1 AND ticket_state IS NOT NULL RETURNING {_COLUMNS}",
        consult_id, float(RETRY_AFTER_SEC),
    )
    return _row(rec) if rec else None


async def finish(pool, row: Dict[str, Any], *, state: str, url: Optional[str], error: Optional[str],
                 final: bool = False) -> Optional[str]:
    """Close the try ``row`` claimed. The resulting state; None when another try has taken over.
    ``final`` uses up the automatic tries: only the button, or a new answer, tries again."""
    rec = await pool.fetchrow(
        "UPDATE orion_consult SET ticket_state = CASE WHEN decision IS NOT DISTINCT FROM $2 THEN $3 ELSE 'waiting' END, "
        "ticket_url = COALESCE($4, ticket_url), ticket_error = $5, "
        "ticket_attempts = CASE WHEN $7 AND decision IS NOT DISTINCT FROM $2 THEN GREATEST(ticket_attempts, $8) "
        "ELSE ticket_attempts END "
        "WHERE consult_id = $1 AND ticket_state = 'filing' AND ticket_tried_at = $6 RETURNING ticket_state",
        row["consult_id"], row.get("decision"), state, url, error, row["ticket_tried_at"], final, AUTO_ATTEMPTS,
    )
    return rec["ticket_state"] if rec else None


async def due(pool, limit: int = 3) -> List[str]:
    rows = await pool.fetch(
        "SELECT consult_id FROM orion_consult WHERE ticket_state = 'waiting' "
        "OR (ticket_state = 'failed' AND ticket_attempts < $1 AND ticket_tried_at < now() - make_interval(secs => $2)) "
        "OR (ticket_state = 'filing' AND ticket_tried_at < now() - make_interval(secs => $3)) "
        "ORDER BY ticket_tried_at NULLS FIRST LIMIT $4",
        AUTO_ATTEMPTS, float(RETRY_AFTER_SEC), float(STALE_CLAIM_SEC), limit,
    )
    return [r["consult_id"] for r in rows]


# --- GitHub ------------------------------------------------------------------------------------


class GitHubIssues:
    """Issues on the one configured repo, as Orion's account (the token the round-up already uses)."""

    def __init__(self, repo: str, *, token_provider: Callable[[], str] = lambda: (
            os.environ.get("ORION_GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""),
            timeout_sec: float = 15.0, transport: Any = None) -> None:
        self.repo = repo.strip().strip("/")
        self._token_provider = token_provider
        self.timeout_sec = timeout_sec
        self._transport = transport

    async def _call(self, method: str, path: str, **kw: Any) -> Any:
        import httpx

        token = (self._token_provider() or "").strip()
        if not token:
            raise TicketError("Hub has no GitHub token", final=True)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", self.repo):
            raise TicketError("Hub's GitHub repo setting is not valid", final=True)
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                   "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "orion-hub"}
        try:
            async with httpx.AsyncClient(timeout=self.timeout_sec, transport=self._transport) as client:
                resp = await client.request(method, f"https://api.github.com/repos/{self.repo}/issues{path}",
                                            headers=headers, **kw)
            if resp.status_code >= 300:
                raise _refusal(resp)
            return resp.json()
        except TicketError:
            raise
        except Exception as exc:  # noqa: BLE001 -- network, timeout or a body that is not JSON
            raise TicketError(f"GitHub could not be reached ({type(exc).__name__})") from exc

    async def find(self, needle: str, *, since: datetime) -> Optional[Dict[str, Any]]:
        """The issue whose body holds ``needle``, among those touched since ``since``. Lists rather than
        searches: GitHub's search index runs behind, and a miss here would file twice."""
        stamp = since.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for page in range(1, MAX_PAGES + 1):
            rows = await self._call("GET", "", params={"state": "all", "sort": "created", "direction": "desc",
                                                        "since": stamp, "per_page": PAGE, "page": page})
            for item in rows:
                if needle in str(item.get("body") or "") and not item.get("pull_request"):
                    return item
            # Newest first: from here on, every issue is older than her answer.
            if rows and str(rows[-1].get("created_at") or stamp) < stamp:
                return None
            if len(rows) < PAGE:
                return None
        raise TicketError("too many recent issues to check whether this one was already filed")

    async def create(self, title: str, body: str, labels: List[str]) -> Dict[str, Any]:
        return await self._call("POST", "", json={"title": title, "body": body, "labels": labels})

    async def get(self, number: int) -> Dict[str, Any]:
        return await self._call("GET", f"/{int(number)}")

    async def patch(self, number: int, fields: Dict[str, Any]) -> Dict[str, Any]:
        return await self._call("PATCH", f"/{int(number)}", json=fields)


def _issue_number(url: str) -> int:
    found = re.search(r"/issues/(\d+)$", url)
    if not found:
        raise TicketError("the saved ticket link is not an issue")
    return int(found.group(1))


def load_personal_hashes() -> set[str]:
    import orion
    from orion.privacy.personal_terms import DENYLIST_REL, load_denylist

    hashes, _ = load_denylist(Path(orion.__path__[0]).resolve().parent / DENYLIST_REL)
    if not hashes:
        raise ValueError("the personal-terms list is empty")
    return hashes


# --- filing ------------------------------------------------------------------------------------


class ConsultTicketFiler:
    def __init__(self, github: Any, *, hashes_loader: Callable[[], set[str]] = load_personal_hashes,
                 guard_loader: Optional[Callable[[], Any]] = None) -> None:
        self._github = github
        self._hashes_loader = hashes_loader
        self._guard_loader = guard_loader

    async def _checks(self) -> Dict[str, Any]:
        """Both privacy checks, loaded. Either one missing means nothing is posted."""
        from orion.memory.mesh_edge import load_guard

        try:
            return {"hashes": self._hashes_loader(),
                    "guard": await asyncio.to_thread(self._guard_loader or load_guard)}
        except Exception as exc:  # noqa: BLE001 -- fail closed
            logger.warning("consult_ticket_check_unavailable err=%s", type(exc).__name__)
            raise TicketError("the private-text check could not load, so nothing was posted") from exc

    async def _try(self, row: Dict[str, Any]) -> tuple[str, Optional[str]]:
        """(state, url) after one try. Raises TicketError / TicketRefused."""
        cid, url = row["consult_id"], row.get("ticket_url")
        issue, look = None, bool(row["ticket_attempts"] > 1 or (row.get("discussion_at") and row.get("decision")))
        if url:
            try:
                issue = await self._github.get(_issue_number(url))
            except TicketError as exc:
                if exc.status in (301, 302, 307, 308):
                    raise TicketError("the ticket was moved to another repo, so it has to be updated by hand",
                                      status=exc.status, final=True) from exc
                if exc.status not in (404, 410):
                    raise
                # Deleted: a yes still needs a ticket.
        if issue is None and look:
            asked = [t for t in (row.get("discussion_at"), row.get("decided_at")) if t]
            issue = await self._github.find(words.marker(cid), since=min(asked) - timedelta(minutes=5))
        if issue is None:
            if not words.wants_issue(row):
                return "nothing_to_file", None
            checks = await self._checks()
            title, body, labels = words.issue_for(row, clean=lambda text: words.scrub(text, **checks))
            made = await self._github.create(title, body, labels)
            return "filed", self._url(made)
        url = self._url(issue)
        change = words.answer_patch(row, issue)
        if change:
            await self._github.patch(_issue_number(url), change)
        return "filed", url

    @staticmethod
    def _url(issue: Dict[str, Any]) -> str:
        url = str(issue.get("html_url") or "")
        if not url:
            raise TicketError("GitHub answered without a ticket link")
        return url

    async def file(self, pool, consult_id: str) -> None:
        """File or update this consult's issue. Never raises: the outcome is on the row."""
        try:
            for _ in range(3):  # again only when her answer changed during the try
                row = await claim(pool, consult_id)
                if row is None:
                    return
                state, url, error, final = "failed", None, None, False
                try:
                    state, url = await asyncio.wait_for(self._try(row), TRY_TIMEOUT_SEC)
                except TicketError as exc:
                    error, final = str(exc), exc.final
                except words.TicketRefused as exc:
                    error = str(exc)
                except asyncio.TimeoutError:
                    error = "GitHub took too long"
                except Exception as exc:  # noqa: BLE001
                    logger.exception("consult_ticket_error id=%s", consult_id)
                    error = f"Hub hit an error ({type(exc).__name__})"
                after = await finish(pool, row, state=state, url=url, error=error, final=final)
                logger.info("consult_ticket id=%s state=%s after=%s url=%s final=%s why=%s", consult_id, state, after, url,
                            final, error)
                # After an error the next tick goes on: an issue GitHub is still saving must be findable first.
                if after != "waiting" or error:
                    return
        except Exception:  # noqa: BLE001 -- her answer is already saved
            logger.exception("consult_ticket_store_failed id=%s", consult_id)

    async def preview(self, pool, *, limit: int = 50) -> Dict[str, Any]:
        """The tickets the briefs on record would give, as if each got a yes and a "Needs discussion"
        now, with the live privacy checks. Read-only: nothing is posted or saved. Counts only, never
        text, so Orion or a session can rerun the check before the first real filing."""
        from scripts.consult_loop import _COLUMNS, _row

        checks = await self._checks()
        recs = await pool.fetch(f"SELECT {_COLUMNS} FROM orion_consult WHERE brief_json IS NOT NULL "
                                "ORDER BY created_at DESC LIMIT $1", int(limit))
        now = datetime.now(timezone.utc)
        out: List[Dict[str, Any]] = []
        for rec in recs:
            row = _row(rec)
            item: Dict[str, Any] = {"consult_id": row["consult_id"], "work_if_yes": bool(words._work_text(row))}
            for asked, change in (("yes", {"decision": "yes", "decided_at": now}),
                                  ("discussion", {"decision": None, "discussion_at": now})):
                try:
                    title, body, _ = words.issue_for({**row, **change},
                                                     clean=lambda text: words.scrub(text, **checks))
                    item[asked] = {"left_out": (title + body).count(words.LEFT_OUT),
                                   "generic_title": title.endswith(f"consult {row['consult_id']}")}
                except words.TicketRefused:
                    item[asked] = {"refused": True}
            out.append(item)
        sides = [i[k] for i in out for k in ("yes", "discussion")]
        return {"briefs": len(out), "guard_phrases": len(getattr(checks["guard"], "phrases", {}) or {}),
                "name_terms": len(checks["hashes"]),
                "with_text_left_out": sum(1 for s in sides if s.get("left_out")),
                "refused": sum(1 for s in sides if s.get("refused")),
                "generic_titles": sum(1 for s in sides if s.get("generic_title")), "consults": out}

    async def file_due(self, pool) -> int:
        ids = await due(pool)
        for cid in ids:
            await self.file(pool, cid)
        return len(ids)
