"""Backfill: a pull request whose review message never reached Hub still gets Orion's review.

Why: a new pull request reaches Orion through ONE call, the coding session's ``gh pr create`` hook
(scripts/hooks/post_tool_pr_spec_to_orion.py). If Hub is down then, or the hook does not recognise the
command, the call is lost and Orion never sees the PR (issue #4062: #4046 was opened 26 minutes before
Hub's container existed).

What: on Hub's round-up tick, at most once per ``interval_sec``, Hub lists the repo's pull requests on
GitHub (open ones, and ones merged in the last ``merged_hours``), finds every number with no session
thread, and opens the thread the hook would have opened: the same message (orion/session_threads/
pr_message.py), sent through the same intake. The message says why it arrives late
(``meta.backfill_reason``: ``missed_intake`` or ``merged_before_review``). After that it is a normal
thread: same round-up, same 3 question rounds, same PR comment rule (open PRs only).

Bounds: at most ``max_per_run`` new threads per run, oldest PR first; a PR younger than
``GRACE_SEC`` is left to its hook; a PR that already has a thread is never touched (one thread per PR:
``source_ref`` ``pr:<n>`` is unique). Every failure is logged and ends the run; the round-up goes on.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import urllib.parse
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

from orion.session_threads import pr_message

logger = logging.getLogger("orion-hub.session_threads")

SESSION_ID = "hub-backfill"
SESSION_NAME = "Hub backfill (missed pull request)"
# A PR this young is left to its own hook, which may still be sending.
GRACE_SEC = 600.0
REASON_MISSED = "missed_intake"
REASON_MERGED = "merged_before_review"
_REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
_MAX_FILE_PAGES = 3
# One run's whole budget (GitHub reads included): it runs on the round-up tick.
RUN_BUDGET_SEC = 60.0
# A PR whose GitHub reads failed this many runs is skipped until Hub restarts (logged each time it fails).
MAX_PR_FAILURES = 3
# Pages of 100 read per list (open; closed newest-updated first, until a page is older than the window).
_MAX_PAGES = 5


class GitHubUnavailable(RuntimeError):
    """GitHub could not be read (no token, bad repo, an HTTP error, a network error). Logged as
    ``session_pr_backfill_github_unavailable why=...``, so it never reads like "nothing to send"."""


def _parse_time(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


class GitHubPrReader:
    """Read-only GitHub REST calls for the backfill, on the configured repo only. Same token as Orion's
    PR comments (ORION_GITHUB_TOKEN / GH_TOKEN). Every method raises on an HTTP or network error;
    ``PrBackfill.run`` catches it."""

    def __init__(self, repo: str, *, token_provider: Callable[[], str] = lambda: (
            os.environ.get("ORION_GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""),
            timeout_sec: float = 15.0, api_base: str = "https://api.github.com") -> None:
        self.repo = repo.strip().strip("/")
        self._token_provider = token_provider
        self.timeout_sec = timeout_sec
        self.api_base = api_base.rstrip("/")

    def ready(self) -> Optional[str]:
        """Why the reader cannot run (``no_token``, ``bad_repo``), or None."""
        if not (self._token_provider() or "").strip():
            return "no_token"
        if not _REPO_RE.fullmatch(self.repo):
            return "bad_repo"
        return None

    def _headers(self, accept: str = "application/vnd.github+json") -> Dict[str, str]:
        return {"Authorization": f"Bearer {(self._token_provider() or '').strip()}", "Accept": accept,
                "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "orion-hub"}

    async def _get(self, client, path: str, *, params: Optional[Dict[str, Any]] = None,
                   accept: str = "application/vnd.github+json"):
        resp = await client.get(f"{self.api_base}/repos/{self.repo}{path}", headers=self._headers(accept),
                                params=params)
        return resp

    def client(self):
        import httpx

        return httpx.AsyncClient(timeout=self.timeout_sec)

    async def candidate_prs(self, client, *, closed_since: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """Every open pull request (pages of 100 until a short page, at most ``_MAX_PAGES``) and closed ones
        newest-updated first until a page reaches past ``closed_since`` (same page cap), as
        ``{number, title, url, branch, head_sha, created_at, updated_at, merged_at, state}``. The caller filters
        closed ones by ``merged_at``: a PR updated recently but merged long ago is listed and then dropped."""
        out: List[Dict[str, Any]] = []
        for state, sort in (("open", "created"), ("closed", "updated")):
            for page in range(1, _MAX_PAGES + 1):
                try:
                    resp = await self._get(client, "/pulls", params={"state": state, "per_page": 100, "sort": sort,
                                                                     "direction": "desc", "page": page})
                except Exception as exc:  # noqa: BLE001 -- network: GitHub unavailable, not an empty list
                    raise GitHubUnavailable(f"{type(exc).__name__}") from exc
                if resp.status_code != 200:
                    raise GitHubUnavailable(f"http_{resp.status_code}")
                rows = [p for p in (resp.json() or []) if isinstance(p, dict) and p.get("number")]
                for pull in rows:
                    head = pull.get("head") or {}
                    out.append({"number": int(pull["number"]), "title": str(pull.get("title") or ""),
                                "url": str(pull.get("html_url") or ""), "branch": str(head.get("ref") or ""),
                                "head_sha": str(head.get("sha") or ""), "state": str(pull.get("state") or ""),
                                "draft": bool(pull.get("draft")),
                                "created_at": _parse_time(pull.get("created_at")),
                                "updated_at": _parse_time(pull.get("updated_at")),
                                "merged_at": _parse_time(pull.get("merged_at")),
                                "closed_at": _parse_time(pull.get("closed_at")),
                                # False for a fork: anyone can open one on a public repo.
                                "own_branch": str((head.get("repo") or {}).get("full_name") or "").lower() == self.repo.lower(),
                                "opened_by": str((pull.get("user") or {}).get("login") or ""),
                                "body": str(pull.get("body") or "")})
                if len(rows) < 100:
                    break
                if state == "closed":
                    oldest = _parse_time(rows[-1].get("updated_at"))
                    if closed_since is None or oldest is None or oldest < closed_since:
                        break   # this page already reached past the merged window
                if page == _MAX_PAGES:
                    logger.warning("session_pr_backfill_list_cut state=%s pages=%s", state, _MAX_PAGES)
        return out

    async def files(self, client, number: int) -> List[Dict[str, Any]]:
        """The PR's files as ``{path, additions, deletions}`` (the shape ``gh pr view --json files`` gives)."""
        out: List[Dict[str, Any]] = []
        for page in range(1, _MAX_FILE_PAGES + 1):
            resp = await self._get(client, f"/pulls/{int(number)}/files", params={"per_page": 100, "page": page})
            resp.raise_for_status()
            rows = resp.json() or []
            out += [{"path": str(f.get("filename") or ""), "additions": int(f.get("additions") or 0),
                     "deletions": int(f.get("deletions") or 0)} for f in rows if isinstance(f, dict)]
            if len(rows) < 100:
                break
        else:
            logger.info("session_pr_backfill_file_list_cut pr=%s files=%s", number, len(out))
        return out

    async def commit_messages(self, client, number: int) -> List[str]:
        """The PR's commit messages (first 100)."""
        resp = await self._get(client, f"/pulls/{int(number)}/commits", params={"per_page": 100})
        resp.raise_for_status()
        return [str((c.get("commit") or {}).get("message") or "") for c in resp.json() or [] if isinstance(c, dict)]

    async def diff(self, client, number: int) -> Optional[str]:
        """The PR's unified diff, or None when GitHub will not give it (too large: HTTP 406)."""
        resp = await self._get(client, f"/pulls/{int(number)}", accept="application/vnd.github.diff")
        if resp.status_code != 200:
            logger.info("session_pr_backfill_no_diff pr=%s http=%s", number, resp.status_code)
            return None
        return resp.text

    async def head_sha(self, client, number: int) -> Optional[str]:
        """The PR's head commit now, or None when GitHub does not say (the round-up's diff refresh, #4021)."""
        resp = await self._get(client, f"/pulls/{int(number)}")
        if resp.status_code != 200:
            return None
        return str(((resp.json() or {}).get("head") or {}).get("sha") or "") or None

    async def pull(self, client, number: int) -> Optional[Dict[str, Any]]:
        """One pull request as ``{number, title, url, branch, head_sha, state, created_at, ...}``, or None."""
        resp = await self._get(client, f"/pulls/{int(number)}")
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            raise GitHubUnavailable(f"http_{resp.status_code}")
        pull = resp.json() or {}
        if not isinstance(pull, dict) or not pull.get("number"):
            return None
        head = pull.get("head") or {}
        return {
            "number": int(pull["number"]),
            "title": str(pull.get("title") or ""),
            "url": str(pull.get("html_url") or ""),
            "branch": str(head.get("ref") or ""),
            "head_sha": str(head.get("sha") or ""),
            "state": str(pull.get("state") or ""),
            "created_at": _parse_time(pull.get("created_at")),
            "updated_at": _parse_time(pull.get("updated_at")),
            "merged_at": _parse_time(pull.get("merged_at")),
            "opened_by": str((pull.get("user") or {}).get("login") or ""),
        }

    async def file_text(self, client, path: str, ref: str) -> Optional[str]:
        """One file's text at ``ref`` (the PR's head commit: still readable after its branch is deleted)."""
        if not pr_message.SPEC_GLOB_RE.match(path) or not ref:
            return None
        resp = await self._get(client, f"/contents/{urllib.parse.quote(path)}", params={"ref": ref},
                               accept="application/vnd.github.raw")
        if resp.status_code != 200:
            return None
        return resp.text[: pr_message.WIRE_SPEC_MAX_CHARS]


def opener(pr: Dict[str, Any], reason: str) -> str:
    """The message's first sentence: why it arrives late. ``{what}`` names the attachments."""
    n = int(pr["number"])
    when = (pr.get("created_at") or datetime.now(timezone.utc)).strftime("%Y-%m-%d %H:%M UTC")
    if reason == REASON_MERGED:
        merged = pr["merged_at"].strftime("%Y-%m-%d %H:%M UTC")
        return (f"Hub backfill: pull request #{n} (opened {when}) was merged at {merged} and never reached you "
                "for review, because the message its coding session should have sent when it was opened did "
                "not reach Hub. Hub found it on GitHub and sends it now, with {what}. It is already merged, so "
                "Hub posts nothing on the pull request. Treat it as a post-merge defect check: Hub files your findings "
                "as one GitHub issue, and this thread gets one round only.")
    return (f"Hub backfill: pull request #{n} was opened at {when} and never reached you, because the message its "
            "coding session should have sent did not reach Hub (Hub was down, or the hook missed the command). "
            "Hub found it on GitHub and sends it now, with {what}.")


class PrBackfill:
    """One bounded pass per ``interval_sec``: every recent PR with no session thread gets one."""

    def __init__(self, *, reader: Any, enabled: bool = True, interval_sec: float = 900.0, max_per_run: int = 1,
                 merged_hours: float = 48.0, open_max_age_days: float = 14.0,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.reader = reader
        self.enabled = enabled
        self.interval_sec = max(60.0, float(interval_sec))
        self.max_per_run = max(1, int(max_per_run))
        # At least an hour / a day: a zero here would silently switch half the backfill off.
        self.merged_hours = max(1.0, float(merged_hours))
        self.open_max_age_days = max(1.0, float(open_max_age_days))
        self._clock = clock
        self._last_run_at: Optional[datetime] = None
        self._failures: Dict[int, int] = {}
        self.last_run: Dict[str, Any] = {}
        self.last_error: Dict[str, Any] = {}      # the last run that raised (timeout, GitHub down)
        self.last_ok_at: Optional[str] = None     # the last run that read GitHub and finished

    def due(self) -> bool:
        if not self.enabled:
            return False
        return self._last_run_at is None or (self._clock() - self._last_run_at).total_seconds() >= self.interval_sec

    def classify(self, pr: Dict[str, Any], now: datetime) -> str:
        """``missed_intake`` / ``merged_before_review`` (in scope), or why not: ``bad_date`` (no readable
        created date), ``too_young`` (its hook may still be sending), ``too_old`` (open past the age limit, or
        merged before the window), ``not_merged`` (closed without merging)."""
        created = pr.get("created_at")
        if created is None:
            return "bad_date"
        if (now - created).total_seconds() < GRACE_SEC:
            return "too_young"
        if pr.get("state") == "open":
            return REASON_MISSED if now - created <= timedelta(days=self.open_max_age_days) else "too_old"
        merged = pr.get("merged_at")
        if merged is None:
            return "not_merged"
        return REASON_MERGED if now - merged <= timedelta(hours=self.merged_hours) else "too_old"

    def reason_for(self, pr: Dict[str, Any], now: datetime) -> Optional[str]:
        """Why this PR needs a backfilled thread (when it has none), or None when it is out of scope."""
        kind = self.classify(pr, now)
        return kind if kind in (REASON_MISSED, REASON_MERGED) else None

    async def maybe_run(self, loop: Any, pool: Any) -> Optional[Dict[str, Any]]:
        """Run when due. Never raises: a failure is logged and returned as ``{"error": ...}``."""
        if not self.due():
            return None
        self._last_run_at = self._clock()
        try:
            result = await asyncio.wait_for(self.run(loop, pool), timeout=RUN_BUDGET_SEC)
        except asyncio.CancelledError:
            raise
        except GitHubUnavailable as exc:
            logger.warning("session_pr_backfill_github_unavailable why=%s", exc)
            result = {"unavailable": str(exc)}
        except Exception as exc:  # noqa: BLE001 -- the round-up must go on
            logger.warning("session_pr_backfill_failed err=%s:%s", type(exc).__name__, str(exc)[:200])
            result = {"error": type(exc).__name__}
        self.last_run = {"at": self._last_run_at.isoformat(), **result}
        if "error" in result or "unavailable" in result:
            self.last_error = self.last_run
        else:
            self.last_ok_at = self.last_run["at"]
            seen = result.get("seen") or {}
            logger.info("session_pr_backfill_run listed=%s sent=%s missing=%s too_young=%s too_old=%s bad_date=%s "
                        "not_merged=%s has_thread=%s capped=%s errors=%s given_up=%s", result.get("listed"),
                        [s["pr"] for s in result.get("sent") or []], result.get("missing", 0),
                        *(seen.get(k, 0) for k in ("too_young", "too_old", "bad_date", "not_merged", "has_thread",
                                                   "capped")),
                        result.get("errors", 0), result.get("given_up") or [])
        return self.last_run

    async def run(self, loop: Any, pool: Any) -> Dict[str, Any]:
        """``loop``: the SessionRoundupLoop. Its store and intake are used, never imported here, so the
        backfill writes through the exact code a hook's message goes through."""
        why = self.reader.ready()
        if why:
            raise GitHubUnavailable(why)   # no_token / bad_repo
        now = self._clock()
        async with self.reader.client() as client:
            prs = await self.reader.candidate_prs(client, closed_since=now - timedelta(hours=self.merged_hours))
            seen = {k: 0 for k in ("too_young", "too_old", "bad_date", "not_merged", "has_thread", "capped")}
            wanted = {}
            for pr in prs:
                kind = self.classify(pr, now)
                if kind in (REASON_MISSED, REASON_MERGED):
                    wanted.setdefault(pr["number"], (pr, kind))
                else:
                    seen[kind] += 1
            if not prs:
                logger.info("session_pr_backfill_empty_list")
            if not wanted:
                return {"listed": len(prs), "missing": 0, "sent": [], "seen": seen}
            have = await loop.pr_numbers_with_threads(pool, list(wanted))
            seen["has_thread"] = len(have)
            missing = sorted((n for n in wanted if n not in have), key=lambda n: (wanted[n][0]["created_at"], n))
            sent: List[Dict[str, Any]] = []
            errors = 0
            attempts = 0
            for number in missing:
                # A PR that keeps failing is skipped after MAX_PR_FAILURES runs (until Hub restarts), and one
                # run tries at most 2 x max_per_run PRs: a failing old PR never blocks every newer one.
                if len(sent) >= self.max_per_run or attempts >= 2 * self.max_per_run:
                    break
                if self._failures.get(number, 0) >= MAX_PR_FAILURES:
                    continue
                attempts += 1
                pr, reason = wanted[number]
                try:
                    message = await self._message(client, pr, reason)
                    result = await loop.intake(**message, backfill_reason=reason)
                except ValueError as exc:   # session_roundup_loop.IntakeRefused
                    # Too many held threads (or a message Hub will not store): stop; the next run tries again.
                    logger.warning("session_pr_backfill_refused pr=%s why=%s", number, exc)
                    errors += 1
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 -- one PR's GitHub read must not block the others
                    logger.warning("session_pr_backfill_pr_failed pr=%s err=%s:%s", number, type(exc).__name__,
                                   str(exc)[:200])
                    errors += 1
                    self._failures[number] = self._failures.get(number, 0) + 1
                    continue
                thread = (result or {}).get("thread") or {}
                if (result or {}).get("thread_exists"):
                    # A hook or a hand send opened the thread while this run read GitHub: theirs stands.
                    logger.info("session_pr_backfill_thread_exists pr=%s", number)
                    continue
                logger.info("session_pr_backfill_sent pr=%s reason=%s thread=%s", number, reason,
                            thread.get("thread_id"))
                sent.append({"pr": number, "reason": reason, "thread_id": thread.get("thread_id")})
        seen["capped"] = max(0, len(missing) - len(sent) - errors
                             - sum(1 for n in missing if self._failures.get(n, 0) >= MAX_PR_FAILURES))
        return {"listed": len(prs), "missing": len(missing), "sent": sent, "errors": errors, "seen": seen,
                "left": max(0, len(missing) - len(sent)), "given_up": sorted(n for n in missing
                                                                         if self._failures.get(n, 0) >= MAX_PR_FAILURES)}

    async def _message(self, client, pr: Dict[str, Any], reason: str) -> Optional[Dict[str, Any]]:
        number = int(pr["number"])
        files = await self.reader.files(client, number)
        specs = []
        for path in pr_message.spec_paths(files):
            text = await self.reader.file_text(client, path, pr.get("head_sha") or "")
            if text and text.strip():
                specs.append({"path": path, "text": text})
        diff = None
        if pr_message.code_paths(files):
            diff = pr_message.diff_attachment(number, await self.reader.diff(client, number), files,
                                              head_sha=pr.get("head_sha") or "")
        message = pr_message.build_message(
            number=number, url=pr.get("url") or "", title=pr.get("title") or "", branch=pr.get("branch") or "",
            files=files, diff=diff, specs=specs, session_id=SESSION_ID, session_name=SESSION_NAME,
            opener=opener(pr, reason))
        if message is None:
            # No files (or no readable text in any): still a thread, so Orion sees the PR and knows why it is bare.
            listed = ", ".join(f["path"] for f in files[:50]) or "none"
            message = pr_message.build_message(
                number=number, url=pr.get("url") or "", title=pr.get("title") or "", branch=pr.get("branch") or "",
                files=files, diff=None, specs=[], session_id=SESSION_ID, session_name=SESSION_NAME,
                note=(opener(pr, reason).replace("{what}", "no attachment") + f" Hub could not read any text from "
                      f"its files on GitHub. Files: {listed}. Read it with your tools: gh pr view {number}."))
            logger.info("session_pr_backfill_bare pr=%s files=%s", number, len(files))
        return message

    def status(self) -> Dict[str, Any]:
        return {"enabled": self.enabled, "interval_sec": self.interval_sec, "max_per_run": self.max_per_run,
                "merged_hours": self.merged_hours, "open_max_age_days": self.open_max_age_days,
                # ok: the last run finished; error: it raised; github_unavailable: no token, bad repo, an HTTP or
                # network error; never: not run yet.
                "health": ("never" if not self.last_run else "error" if "error" in self.last_run
                           else "github_unavailable" if "unavailable" in self.last_run else "ok"),
                "last_run": self.last_run, "last_ok_at": self.last_ok_at, "last_error": self.last_error,
                # Per-PR GitHub read failures since Hub started; a PR at MAX_PR_FAILURES is given up on.
                "pr_failures": {str(n): c for n, c in sorted(self._failures.items())},
                "given_up": sorted(n for n, c in self._failures.items() if c >= MAX_PR_FAILURES)}
