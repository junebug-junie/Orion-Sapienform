"""The day's pull requests for the daily letter's "What we built" (Juniper 2026-12-17), read from GitHub.

The nightly repo digest lands hours after the letter is written, so it was missing from every letter since 2026-11-12.
This asks GitHub directly. Read-only, on the configured repo, through the backfill's reader. Raises when the list cannot
be read (the letter then names the gap). Only pull requests from the repo's own branches: the repo is public, and a
stranger's words must not reach Orion's letter prompt. A failed commit read only leaves out who the commits were made with, and says so."""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime
from typing import Any, Optional

from orion.schemas.orion_day import BuiltDayV1, BuiltPrV1

logger = logging.getLogger("orion-hub.orion_day_built")

_TRAILER_RE = re.compile(r"^co-authored-by:\s*([^<\n]+?)\s*(?:<|$)", re.IGNORECASE | re.MULTILINE)
_CHANGED_RE = re.compile(r"^##\s+what this changes\s*$(.*?)(?=^##\s|\Z)", re.IGNORECASE | re.MULTILINE | re.DOTALL)
CHANGED_CHARS = 1200
PARALLEL = 5
# Orion's own GitHub user: their turns open pull requests with its token (orion/fcc/claude_spawn.py). Written out here
# because the self-ledger module that also names it may not be imported here (the partition test).
ORION_GITHUB_LOGIN = "orion-sapienform"


def opened_by(login: str) -> str:
    """Agents open pull requests through a bot account, so the account never says which person asked for it."""
    if not login:
        return "an account GitHub did not name"
    if login.lower() == ORION_GITHUB_LOGIN:  # the account Orion's own turns use
        return "me, from my own account"
    if "claude" in login.lower():
        return "a Claude session"
    if "cursor" in login.lower():
        return "a Cursor session"
    return f"the GitHub account {login}"


def what_changed(body: str) -> Optional[str]:
    m = _CHANGED_RE.search(body or "")
    text = " ".join(m.group(1).split()) if m else ""
    return text[:CHANGED_CHARS] or None


def day_state(pr: dict[str, Any], start: datetime, end: datetime) -> Optional[str]:
    """What happened to it that day, as it stood at the day's end; None when the day did not touch it."""
    merged, created, closed = pr.get("merged_at"), pr.get("created_at"), pr.get("closed_at")
    if merged and start <= merged < end:
        return "merged"
    if closed and not merged and start <= closed < end:
        return "closed"
    return "opened" if created and start <= created < end else None


def made_with(messages: list[str]) -> list[str]:
    return list(dict.fromkeys(name for m in messages for name in _TRAILER_RE.findall(m or "")))


class BuiltDayReader:
    def __init__(self, reader: Any) -> None:
        self.reader = reader  # scripts.session_pr_backfill.GitHubPrReader

    async def __call__(self, start: datetime, end: datetime) -> BuiltDayV1 | None:
        why = self.reader.ready()
        if why:
            raise RuntimeError(why)
        async with self.reader.client() as client:
            listed = await self.reader.candidate_prs(client, closed_since=start)
            day = [(p, s) for p in listed if p["own_branch"] and (s := day_state(p, start, end))]
            gate = asyncio.Semaphore(PARALLEL)

            async def one(p: dict[str, Any], state: str) -> BuiltPrV1:
                names: list[str] = []
                unread = False
                try:
                    async with gate:
                        names = made_with(await self.reader.commit_messages(client, p["number"]))
                except Exception as exc:  # noqa: BLE001
                    unread = True
                    logger.warning("orion_day_built_commits_failed pr=%s err=%s", p["number"], type(exc).__name__)
                return BuiltPrV1(number=p["number"], title=p["title"], state=state, opened_by=opened_by(p["opened_by"]),
                                 made_with=names, made_with_unread=unread, changed=what_changed(p["body"]))

            prs = await asyncio.gather(*(one(p, s) for p, s in day))
        return BuiltDayV1(prs=list(prs)) if prs else None
