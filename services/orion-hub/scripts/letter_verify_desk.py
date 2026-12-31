"""What Hub keeps and checks for the live check of a merged letter fix (orion/chores/letter_verify.py).

``LetterChoreDesk`` owns this as ``verify`` and lends it its stores, its clock and its private-name check. How a check stands
is always worked out from the stored ``letter_chore`` rows. The Redis card holds only what no row says: the title, the chat
it reports to, the touched services, and which notices went out.

``status`` runs on Prime's 15 minute poll: it sees merges on GitHub, ends a check after 14 days, tells Curiosity about a
confirmed fix, and names the one check to offer. A check that waits for a deploy is looked at in one background task, so
git and docker never hold up Prime's answer. Hub sees only this machine's containers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional

from orion.chores import letter_chore as lc
from orion.chores import letter_verify as lv
from orion.chores.turn import merged_at_of, merged_when, pull_coords, pull_in_repo, repo_name
from orion.schemas.intention import INTENTION_CARRY_STEP_KEY, INTENTION_CARRY_TAG, intention_correlation_id, intention_run_id
from scripts.letter_chore_desk import (
    ENDED_REASON,
    LET_GO_REASON,
    LET_GO_RUNNING_REASON,
    RECEIPTS_SQL,
    RUN_EVENTS_SQL,
    LetterChoreInvalid,
    LetterChoreUnavailable,
    _loads,
)

logger = logging.getLogger("orion-hub.letter_verify")

NOTICE_TIMEOUT_SEC = 10.0  # a notice goes out while a lock is held
NO_REPLY_REASON = "Hub has no record of its reply"
OWN = ("evidence_own_record", "the evidence is this check's own record, or a letter")
EXPIRED_REASON = "14 days passed and nothing confirmed it"
GITHUB_BUDGET_SEC = 2.0  # Prime waits 4 s for the whole status answer
COMMAND_TIMEOUT_SEC = 60.0
FILE_PAGES = 30  # GitHub lists at most 3000 files of a pull request, 100 a page
EVIDENCE_CAP = 600
REPO = "/repo"

ACT_EXISTS_SQL = "SELECT 1 FROM grammar_acts WHERE act_id = $1"
# One row each: when it was made (``at``) and every id it carries (``text``), so this check's own records can be told apart.
EVIDENCE_SQL = {
    "act": ("SELECT coalesce(opened_at, closed_at) AS at, concat_ws(' ', object_ref, correlation_id, trace_id, parent_act_id) AS text "
            "FROM grammar_acts WHERE act_id = $1"),
    "experience": ("SELECT occurred_at AS at, source_kind, concat_ws(' ', source_ref, subject_ref, correlation_id, "
                   "array_to_string(related_refs, ' '), payload_json::text) AS text "
                   "FROM temporal_self_event WHERE event_id = $1"),
    "corr": ("SELECT created_at AS at, workflow AS text FROM harness_turn_trace WHERE correlation_id = $1 "
             "ORDER BY created_at DESC LIMIT 1"),
}
# When the turn began to look: its last GPU grant. A deploy from its time in the queue is one it saw.
GRANTED_SQL = "SELECT max(generated_at) FROM durable_resource_events WHERE run_id = $1 AND event = 'run.resource_granted'"
_FRACTION = re.compile(r"\.(\d+)")
_VERBS = ("verify_offered", "verify_refused")


async def run_command(argv: list[str]) -> tuple[int, str]:
    """(exit code, stdout). A command that cannot start or takes too long is -1."""
    try:
        proc = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    except OSError:
        return -1, ""
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), COMMAND_TIMEOUT_SEC)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
        proc.kill()
        await proc.wait()
        if isinstance(exc, asyncio.CancelledError):
            raise
        return -1, ""
    return int(proc.returncode or 0), out.decode("utf-8", "replace")


async def read_pull(url: str) -> Optional[dict[str, Any]]:
    """GitHub's record of one pull request, or None when unread."""
    from scripts.chore_routes import _token, fetch_pull

    coords, token = pull_coords(url), _token()
    if coords is None or not token:
        return None
    status, body = await fetch_pull(*coords, token)
    return body if status == 200 and isinstance(body, dict) else None


async def read_files(url: str) -> Optional[list[str]]:
    """Every path a pull request touched, a renamed file under both names. None when any page is unread."""
    import httpx

    from scripts.chore_routes import _token

    coords, token = pull_coords(url), _token()
    if coords is None or not token:
        return None
    owner, repo, number = coords
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "orion-hub"}
    paths: list[str] = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        for page in range(1, FILE_PAGES + 1):
            resp = await client.get(f"https://api.github.com/repos/{owner}/{repo}/pulls/{number}/files", headers=headers,
                                    params={"per_page": 100, "page": page})
            rows = resp.json() if resp.status_code == 200 else None
            if not isinstance(rows, list):
                return None
            paths += [str(r[k]) for r in rows if isinstance(r, dict) for k in ("filename", "previous_filename") if r.get(k)]
            if len(rows) < 100:
                break
    return paths


def docker_time(text: str) -> Optional[datetime]:
    """Docker prints nanoseconds. Hub's Python reads exactly six digits."""
    return merged_when(_FRACTION.sub(lambda m: "." + m.group(1)[:6].ljust(6, "0"), text.strip()))


class LetterVerifyDesk:
    def __init__(self, desk: Any, *, pull_reader: Callable[[str], Awaitable[Optional[dict[str, Any]]]] = read_pull,
                 files_reader: Callable[[str], Awaitable[Optional[list[str]]]] = read_files,
                 runner: Callable[[list[str]], Awaitable[tuple[int, str]]] = run_command,
                 outreach_provider: Callable[[], Any] = lambda: None) -> None:
        self._desk = desk
        self._outreach_provider = outreach_provider
        self._pull_reader = pull_reader
        self._files_reader = files_reader
        self._runner = runner
        self._deploy_task: Optional[asyncio.Task] = None

    # --- what is stored -------------------------------------------------------------------------

    @staticmethod
    def _by_day(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        days: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            days.setdefault(row["day"], []).append(dict(row))
        return days

    async def _stand(self, ref: str) -> tuple[str, int, int, list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        """(day, pull request, attempt, the letter's rows, how its check stands, its small facts). Invalid when no merged
        letter fix is behind this reference."""
        parts = lv.parse_ref(ref)
        if parts is None:
            raise LetterChoreInvalid(f"not a letter check: {ref[:80]!r}")
        day, pr, attempt = parts
        rows = self._by_day(await self._desk.moments()).get(day, [])
        st = lv.state_of(rows)
        if st is None or st["pr"] != pr:
            raise LetterChoreInvalid(f"PR #{pr} is not a merged fix from the daily letter of {day}")
        return day, pr, attempt, rows, st, await self._card(day)

    async def _card(self, day: str) -> dict[str, Any]:
        return dict(lc.card_of(await self._desk._load(), day).get("verify") or {})

    async def _event(self, day: str, verdict: str, st: Mapping[str, Any], attempt: Optional[int], *,
                     at: Optional[datetime] = None, **facts: Any) -> None:
        own = {} if attempt is None else {"attempt": attempt, "concern_id": lv.concern_id_for(day, st["pr"], attempt)}
        await self._desk._event(day, verdict, {**own, "pr_number": st["pr"], "pr_url": st["pr_url"], **facts}, at=at)

    # --- Prime's poll ---------------------------------------------------------------------------

    async def status(self, rows: list[dict[str, Any]], progress: Mapping[str, Any]) -> Optional[str]:
        """The one check to offer now, or None. The oldest merge comes first."""
        rows = rows + await self._settle_merged(progress)
        now, offer, waiting = self._desk._clock(), None, []
        for day, mine in sorted(self._by_day(rows).items()):
            st = lv.state_of(mine)
            if st is None:
                continue
            card = dict(lc.card_of(progress, day).get("verify") or {})
            if lv.is_over(st, now):
                await self._expire(day, st["pr"])
            elif st["status"] == "verified_fixed":
                await self._tell_curiosity(day, st, mine, card)
            elif st["status"] == "waiting_deploy" and card.get("rearm_attempt") != st["attempt"] + 1:
                if st["rearms"] < lv.MAX_REARMS and st["attempt"] < lv.MAX_ATTEMPTS:
                    waiting.append((day, st, card))
            elif st["status"] == "waiting_deploy" or lv.due(st, now):
                attempt = st["attempt"] + (st["status"] == "waiting_deploy")
                offer = offer or lv.event_ref(day, st["pr"], attempt)
        if waiting and (self._deploy_task is None or self._deploy_task.done()):
            self._deploy_task = asyncio.create_task(self._watch_deploys(waiting))
        return offer

    async def _settle_merged(self, progress: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Store the merge of every letter fix that waits for one. All are asked at once; an unread one is asked again."""
        cards = {day: card["pr"] for day, card in (progress.get("letters") or {}).items()
                 if card.get("state") == "review" and pull_in_repo(card.get("pr") or "", repo_name())}
        if not cards:
            return []
        tasks = {asyncio.create_task(self._pull_reader(url)): (day, url) for day, url in cards.items()}
        done, late = await asyncio.wait(tasks, timeout=GITHUB_BUDGET_SEC)
        for task in late:
            task.cancel()
        found: list[dict[str, Any]] = []
        for task in done:
            day, url = tasks[task]
            if task.exception() is not None or task.result() is None:
                logger.warning("letter_verify_pr_unread day=%s err=%s", day, type(task.exception()).__name__)
                continue
            pull = task.result()
            merged = merged_at_of(pull)
            if merged is None:
                continue
            facts = {"pr_url": url, "pr_number": pull_coords(url)[2], "merged_at": merged,
                     "merge_commit_sha": str(pull.get("merge_commit_sha") or "")}
            await self._desk._event(day, "done", {"concern_id": lc.concern_id_for(day), **facts}, at=merged_when(merged))
            await self._desk._note(day, verdict="done", verify={"title": self._desk.clean(pull.get("title"))})
            logger.info("letter_verify_merged day=%s pr=%s merged_at=%s", day, facts["pr_number"], merged)
            found.append({"day": day, "verdict": "done", "occurred_at": merged_when(merged), **facts})
        if late:
            logger.warning("letter_verify_github_budget unanswered=%d", len(late))
        return found

    async def _expire(self, day: str, pr: int) -> None:
        async with self._desk._end_lock:
            st = lv.state_of(self._by_day(await self._desk.moments()).get(day, []))
            if st is not None and lv.is_over(st, self._desk._clock()):
                await self._event(day, "unverified_expired", st, None)
                await self._tell_unanswered(day, st, st["attempt"], await self._card(day), EXPIRED_REASON, over=True)
                logger.info("letter_verify_expired day=%s pr=%s last=%s", day, pr, st["status"])

    async def _tell_curiosity(self, day: str, st: Mapping[str, Any], rows: list[dict[str, Any]], card: Mapping[str, Any]) -> None:
        """Queue one focus about a confirmed fix, once. While another focus holds the one slot, or the store is down, it is
        asked again on each poll until TELL_CURIOSITY has passed. A focus of these words that was queued earlier is an end."""
        from orion.curiosity.focus import (JUNIPER_PROTECTED, LETTER_VERIFY_CORRELATION_PREFIX, ORIGIN_SELF, PENDING_KEPT,
                                           FocusRefused, queue_focus)

        if card.get("curiosity_notified"):
            return
        if self._desk._clock() - st["ended_at"] > lv.TELL_CURIOSITY:
            await self._desk._note(day, verify={"curiosity_notified": 1})
            logger.warning("letter_verify_curiosity_untold day=%s pr=%s", day, st["pr"])
            return
        act = (lv.attempt_end(rows, st["attempt"]) or {}).get("act_id")
        known = bool(act) and await self._desk._sql("fetchval", ACT_EXISTS_SQL, act) is not None
        if not known:
            logger.warning("letter_verify_focus_act_unverified day=%s act=%s", day, act or "-")
        try:
            # The words come from the stored row, so a second try has the same focus id and cannot queue it twice.
            await queue_focus(
                self._desk._pool_provider(), question=lv.focus_question(st["pr"], st["summary"], st["evidence"]),
                why=lv.focus_why(day, st["evidence"], st["result_chars"]), origin=ORIGIN_SELF, keep_pending=True,
                chat_correlation_id=f"{LETTER_VERIFY_CORRELATION_PREFIX}{st['pr']}",
                refs=[{"kind": "act", "id": act}] if known else [])
            said = "queued"
        except FocusRefused as exc:
            if str(exc).startswith((PENDING_KEPT, JUNIPER_PROTECTED)):
                logger.info("letter_verify_curiosity_slot_taken day=%s pr=%s", day, st["pr"])
                return
            said = f"not queued: {str(exc)[:80]}"
        except Exception as exc:  # noqa: BLE001 -- asked again on the next poll
            logger.warning("letter_verify_focus_unwritten day=%s err=%s", day, type(exc).__name__)
            return
        await self._desk._note(day, verify={"curiosity_notified": 1})
        logger.info("letter_verify_curiosity day=%s pr=%s %s", day, st["pr"], said)

    # --- the deploy a check waits for -----------------------------------------------------------

    async def _watch_deploys(self, waiting: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> None:
        for day, st, card in waiting:
            try:
                deployed = await self._deployed(day, st, card)
                attempt = lv.rearmed(st, deployed=deployed, now=self._desk._clock())
                if attempt is not None:
                    await self._desk._note(day, verify={"rearm_attempt": attempt, "rearm_at": self._desk._clock().isoformat()})
                    logger.info("letter_verify_rearmed day=%s pr=%s attempt=%s", day, st["pr"], attempt)
            except Exception as exc:  # noqa: BLE001 -- looked at again on the next poll
                logger.warning("letter_verify_deploy_unread day=%s err=%s", day, type(exc).__name__)

    async def _deployed(self, day: str, st: Mapping[str, Any], card: Mapping[str, Any]) -> bool:
        """The merge is in the checkout deploys are built from, and the services it touches were built and started since."""
        pulled_at = await self._pulled_at(st)
        if pulled_at is None:
            return False
        services, _away, builds = await self._here(day, st, card)
        if not services:
            return st["rearms"] == 0  # nothing is built for it, so the checkout itself is the deploy: one more try
        since = lv.running_since(builds, services, pulled_at=pulled_at)
        return since is not None and (st["tried_at"] is None or since > st["tried_at"])

    async def _runs_since(self, day: str, st: Mapping[str, Any], card: Mapping[str, Any]) -> tuple[Optional[datetime], list[str]]:
        """(when this fix started to run here or None while it does not, touched services that do not run here). The time
        of the pull itself when no service of this machine is built for it, as for a script or a migration."""
        pulled_at = await self._pulled_at(st)
        if pulled_at is None:
            return None, []
        services, away, builds = await self._here(day, st, card)
        return (lv.running_since(builds, services, pulled_at=pulled_at) if services else pulled_at), away

    async def _here(self, day: str, st: Mapping[str, Any], card: Mapping[str, Any]
                    ) -> tuple[list[str], list[str], list[tuple[str, datetime, datetime]]]:
        """(touched services this machine runs or builds, the names of those it does neither for, what runs here)."""
        services = await self._services(day, st, card)
        if not services:
            return [], [], []
        builds = await self._builds()
        running, here, away = {name for name, _, _ in builds}, [], []
        for service in services:
            plain = service.removesuffix(lv.UNSEEN)
            name = plain.partition(":")[0]
            if service != plain and name not in running:
                away.append(name)
            else:
                here.append(plain)
        return here, away, builds

    async def _git(self, *args: str) -> tuple[int, str]:
        code, out = await self._runner(["git", "-c", f"safe.directory={REPO}", "-C", REPO, *args])
        if code == -1:
            raise LetterChoreUnavailable("the checkout could not be read")
        return code, out

    async def _pulled_at(self, st: Mapping[str, Any]) -> Optional[datetime]:
        """When the checkout first held the merge, from git's own log of where HEAD was. None while it does not."""
        sha = st["sha"] or "-"
        if (await self._git("merge-base", "--is-ancestor", sha, "HEAD"))[0] != 0:
            return None
        since, heads = await self._git("rev-list", "--ancestry-path", f"{sha}..HEAD"), await self._git(
            "log", "-g", "-n", "1000", "--date=unix", "--format=%H %gd", "HEAD")
        holds = {sha, *since[1].split()}
        found = (re.fullmatch(r"(\w+) .*@\{(\d+)\}", line) for line in heads[1].splitlines())
        times = [int(m.group(2)) for m in found if m and m.group(1) in holds]
        if not times:
            raise LetterChoreUnavailable("git does not say when the merge was pulled")
        return max(st["merged_at"], datetime.fromtimestamp(min(times), timezone.utc))

    async def _services(self, day: str, st: Mapping[str, Any], card: Mapping[str, Any]) -> list[str]:
        services = card.get("services")
        if services is None:
            services = await self._touched(st["pr_url"])
            if services is None:
                raise LetterChoreUnavailable("the services this fix touches could not be read")
            await self._desk._note(day, verify={"services": services})
        return services

    async def _touched(self, url: str) -> Optional[list[str]]:
        paths = await self._files_reader(url)
        if paths is None:
            return None
        modes: dict[str, str] = {}
        for group, compose in zip(lv.deploy_paths(paths), (False, True)):
            if not group:
                continue
            code, out = await self._runner(["python3", f"{REPO}/scripts/rebuild_affected_services.py", "--plan", "--paths", *group])
            if code != 0:
                return None
            for name, _, mode in (line.strip().partition("\t") for line in out.splitlines() if "\t" in line):
                modes.setdefault(name, "recreate" if compose else mode)  # a compose file changes the container, not the image
        code_paths, compose_paths = lv.deploy_paths(paths)
        unseen = lv.unseen_services(code_paths, modes)
        named = {*modes, *(s.removesuffix(lv.UNSEEN) for s in unseen)}
        unseen += [s.replace(lv.UNSEEN, f":recreate{lv.UNSEEN}") for s in lv.unseen_services(compose_paths, named)]
        if not modes and not unseen and lv.unplaced(code_paths):
            unseen = [f"{lv.SHARED}{lv.UNSEEN}"]
        return sorted([f"{name}:recreate" if mode == "recreate" else name for name, mode in modes.items()] + unseen)

    async def _builds(self) -> list[tuple[str, datetime, datetime]]:
        """(service, image built, container created) for every running container of a compose service. Never empty because
        docker did not answer."""
        code, out = await self._runner(["docker", "ps", "-q", "--no-trunc"])
        if code != 0:
            raise LetterChoreUnavailable("the containers could not be read")
        ids = out.split()
        if not ids:
            return []
        # A container that ends between the two calls makes docker exit 1, and the others are still printed.
        code, out = await self._runner(["docker", "inspect", "--format", '{{json .Created}} {{.Image}} '
                                     '{{json (index .Config.Labels "com.docker.compose.project.working_dir")}}', *ids])
        rows = [line.split(" ", 2) for line in out.splitlines() if line.count(" ") >= 2]
        images = sorted({image for _, image, _ in rows})
        if code == -1 or not images:
            raise LetterChoreUnavailable("the containers could not be read")
        code, out = await self._runner(["docker", "image", "inspect", "--format", "{{.Id}} {{.Created}}", *images])
        if code == -1 or not out.strip():
            raise LetterChoreUnavailable("the images could not be read")
        built = {ident: docker_time(at) for ident, _, at in (line.partition(" ") for line in out.splitlines())}
        found = []
        for created, image, folder in rows:
            name, made, start = PurePosixPath(json.loads(folder) or "").name, built.get(image), docker_time(json.loads(created))
            if name and made and start:
                found.append((name, made, start))
        return found

    # --- what Prime tells -----------------------------------------------------------------------

    async def lived(self, verb: str, ref: str, *, seated: Optional[bool] = None, let_go: bool = False) -> dict[str, Any]:
        """Store that Prime was offered this check, said no, or that its run ended with no delivered answer."""
        async with self._desk._end_lock:
            day, pr, attempt, rows, st, card = await self._stand(ref)
            end = lv.attempt_end(rows, attempt)
            if verb == "verify_ended":
                return await self._ended(day, attempt, rows, st, card, end, let_go=let_go)
            if verb not in _VERBS:
                raise LetterChoreInvalid(f"not a moment of a check: {verb!r}")
            if end is not None or any(r["verdict"] == verb and r.get("attempt") == attempt for r in rows):
                return {"stored": True}
            self._must_be_open(ref, st, attempt, card)
            await self._event(day, verb, st, attempt, seated=seated if verb == "verify_offered" else None)
            return {"stored": True}

    @staticmethod
    def _must_be_open(ref: str, st: Mapping[str, Any], attempt: int, card: Mapping[str, Any]) -> None:
        if not lv.answerable(st, attempt, rearm_attempt=card.get("rearm_attempt")):
            raise LetterChoreInvalid(f"{ref} is not open: the check is at attempt {st['attempt']}, {st['status']}")

    async def _ended(self, day: str, attempt: int, rows: list[dict[str, Any]], st: Mapping[str, Any], card: Mapping[str, Any],
                     end: Optional[dict[str, Any]], *, let_go: bool) -> dict[str, Any]:
        """The run's own events say whether it ever got a GPU. An attempt that already ended keeps its end."""
        if end is not None:
            never = end["verdict"] == "verify_never_ran"
            return {"stored": True, "ran": False, "reason": end.get("reason") or ""} if never else {"stored": False, "ran": True}
        if st["status"] == "unverified_expired":
            return {"stored": False, "ran": True}
        self._must_be_open(lv.event_ref(day, st["pr"], attempt), st, attempt, card)
        run_id = intention_run_id(lv.concern_id_for(day, st["pr"], attempt))
        events = await self._desk._sql("fetch", RUN_EVENTS_SQL, run_id)
        events = [{"event": r["event"], "detail": _loads(r["detail"])} for r in events]
        reason = lc.never_ran_reason(events)
        verdict = "verify_unclear" if reason is None else "verify_never_ran"
        reason = (LET_GO_RUNNING_REASON if let_go else ENDED_REASON) if reason is None else (
            LET_GO_REASON if let_go else self._desk.clean(reason))
        await self._event(day, verdict, st, attempt, run_id=run_id, reason=reason, act_id=self._act(rows, attempt),
                          cause=lc.no_reply_cause(events, let_go=let_go))
        await self._tell_unanswered(day, st, attempt, card, NO_REPLY_REASON if reason == ENDED_REASON else reason)
        logger.info("letter_verify_ended day=%s pr=%s attempt=%s verdict=%s", day, st["pr"], attempt, verdict)
        if verdict == "verify_unclear":
            return {"stored": False, "ran": True}
        return {"stored": True, "ran": False, "reason": reason}

    async def _tell_unanswered(self, day: str, st: Mapping[str, Any], attempt: int, card: Mapping[str, Any], reason: str,
                               *, over: bool = False) -> None:
        """Juniper was told that this check runs, so tell her in the same chat that no answer comes. Not when the reply is
        already there. ``over``: the 14 days ended, and any earlier try she was told about is enough. Best effort: a miss is
        logged, and how the check ended is stored either way."""
        from scripts.intention_order import DELIVERED_SQL

        chat, outreach = card.get("route_target"), self._outreach_provider()
        told_of = card.get("start_told_attempt")
        if outreach is None or not chat or not told_of or (told_of != attempt and not over):
            return
        concern = lv.concern_id_for(day, st["pr"], attempt)
        try:
            if await self._desk._sql("fetchval", DELIVERED_SQL, intention_correlation_id(concern), chat):
                return
            told = await asyncio.wait_for(outreach.record_in_thread(
                text=lv.end_notice(day, st["pr"], reason), session_id=chat, source_tag=INTENTION_CARRY_TAG,
                correlation_id=lv.end_correlation_id(st["pr"], attempt),
                meta={"concern_id": concern, "run_id": intention_run_id(concern), "door_policy": INTENTION_CARRY_TAG}), NOTICE_TIMEOUT_SEC)
            logger.info("letter_verify_end_notice day=%s pr=%s attempt=%s stored=%s", day, st["pr"], attempt, bool(told))
        except Exception as exc:  # noqa: BLE001
            logger.warning("letter_verify_end_untold day=%s pr=%s err=%s", day, st["pr"], type(exc).__name__)

    @staticmethod
    def _act(rows: Iterable[Mapping[str, Any]], attempt: int) -> Optional[str]:
        return next((r.get("act_id") for r in rows if r["verdict"] == "verify_taken" and r.get("attempt") == attempt), None)

    # --- the order ------------------------------------------------------------------------------

    async def row(self, ref: str, session: Callable[[], Optional[str]]) -> Optional[dict[str, Any]]:
        """What the turn's task is built from, or None when this check is not open. The chat it reports to is kept before
        the order goes out, so an order sent twice reports to one chat."""
        try:
            day, pr, attempt, _rows, st, card = await self._stand(ref)
            self._must_be_open(ref, st, attempt, card)
        except LetterChoreInvalid:
            return None
        target = card.get("route_target") if card.get("route_attempt") == attempt else None
        if not target:
            target = session()
            if not target:
                raise LetterChoreUnavailable("no chat to report to yet")
            await self._desk._note(day, verify={"route_target": target, "route_attempt": attempt})
        return {"pr_url": st["pr_url"], "title": card.get("title") or "", "sha": st["sha"], "merged_at": st["merged_at"],
                "slip": st["slip"], "route_target": target}

    async def taken(self, order: Any, *, at: Optional[datetime] = None) -> None:
        """The run is registered. A miss is logged and written again at delivery: the order stands."""
        try:
            day, _pr, attempt, _rows, st, _card = await self._stand(order.event_ref)
            await self._event(day, "verify_taken", st, attempt, at=at, act_id=order.prime_act_id, run_id=order.run_id)
        except (LetterChoreUnavailable, LetterChoreInvalid) as exc:
            logger.warning("letter_verify_taken_unwritten run=%s err=%s", order.run_id, exc)

    async def claim_start(self, ref: str) -> bool:
        """True once per attempt: the caller may post the start notice. Claimed first, so a crash loses it, never doubles it."""
        day, _pr, attempt = lv.parse_ref(ref)
        try:
            if ((await self._card(day)).get("start_notified_attempt") or 0) >= attempt:
                return False
            await self._desk._note(day, verify={"start_notified_attempt": attempt})
            return True
        except LetterChoreUnavailable as exc:
            logger.warning("letter_verify_start_unclaimed ref=%s err=%s", ref, exc)
            return False

    async def start_told(self, ref: str) -> None:
        """The start notice is in the chat, so its end is told there too."""
        day, _pr, attempt = lv.parse_ref(ref)
        try:
            await self._desk._note(day, verify={"start_told_attempt": attempt})
        except LetterChoreUnavailable as exc:
            logger.warning("letter_verify_start_told_unwritten ref=%s err=%s", ref, exc)

    # --- the verdict ----------------------------------------------------------------------------

    async def settle(self, req: Any, run: Mapping[str, Any], text: str, *,
                     ordered_at: Optional[datetime] = None) -> dict[str, Any]:
        """``{"detail"}`` when the verdict is stored, ``{"not_ready"}`` while the turn's record is not there yet. Called only
        when the reply is in the chat."""
        async with self._desk._end_lock:
            days = self._by_day(await self._desk.moments())
            found = next(((day, st, k) for day, mine in days.items() if (st := lv.state_of(mine)) is not None
                          for k in range(1, lv.MAX_ATTEMPTS + 1) if lv.concern_id_for(day, st["pr"], k) == req.concern_id), None)
            if found is None:
                raise LetterChoreInvalid("no merged letter fix is behind this check")
            day, st, attempt = found
            end = lv.attempt_end(days[day], attempt)
            if end is not None:
                return {"detail": lv.delivery_detail(end["verdict"], end.get("reason") or "", attempt=attempt)}
            if st["status"] == "unverified_expired":
                return {"detail": lv.delivery_detail("verify_unclear", "it answered after its 14 days", attempt=attempt)}
            step = (run.get("harness_steps") or {}).get(INTENTION_CARRY_STEP_KEY) or {}
            reply = lc.with_cut_short(lv.read_reply(text), step)
            kind, reason, cause, chars, looked_at = reply["kind"], reply["reason"], reply.get("cause"), None, None
            if kind == "verified_fixed":
                turns = await self._desk._sql("fetch", RECEIPTS_SQL, lv.workflow_of(req.concern_id))
                turn = step.get("turn_correlation_id")
                if not turns or (turn and not any(str(r["correlation_id"]) == str(turn) for r in turns)):
                    return {"not_ready": "the turn's own record is not stored yet"}
                since, away = await self._runs_since(day, st, await self._card(day))
                refusal, chars = (None, None) if since is None else await self._weigh(day, st, reply["evidence"], turns, since)
                if since is None:
                    kind, cause = "not_deployed", "build_not_running"
                    reason = "it said fixed, but not every service this fix touches runs a build with the merge"
                elif refusal and not (away and refusal[0] in lv.SLIPS):  # no wording can count where Hub cannot see
                    # Older than the containers is no answer yet, and a later try can give one.
                    kind = "not_deployed" if refusal == lv.BEFORE_DEPLOY else "verify_unclear"
                    cause, reason = refusal[0], f"it said fixed, but {refusal[1]}"
                elif away == [lv.SHARED]:
                    kind, cause = "verify_unclear", "no_known_service"
                    reason = "it said fixed, but no service is known to run the files it changed"
                elif away:
                    kind, cause = "verify_unclear", "other_machine"
                    reason = f"it said fixed, but Hub cannot see from this machine whether {', '.join(away)} runs it"
            if kind == "not_deployed":
                granted = await self._desk._sql("fetchval", GRANTED_SQL, req.run_id)
                looked_at = granted.isoformat() if granted is not None else None
            # Checked whole and cut after: a name cut in half is not found.
            reason = self._desk.clean(reason)[: lc.REASON_CAP]
            evidence = self._desk.clean(reply["evidence"])[:EVIDENCE_CAP]
            act = self._act(days[day], attempt) or (run.get("carry") or {}).get("prime_act_id")
            # The same row again is a no-op, so a yes whose row was lost gets it here.
            await self._event(day, "verify_taken", st, attempt, at=ordered_at, act_id=act, run_id=req.run_id)
            await self._event(day, kind, st, attempt, act_id=act, run_id=req.run_id, reason=reason, cause=cause, evidence=evidence,
                              result_chars=chars, looked_at=looked_at)
            logger.info("letter_verify_settled day=%s pr=%s attempt=%s run=%s verdict=%s cause=%s", day, st["pr"], attempt, req.run_id, kind, cause)
            return {"detail": lv.delivery_detail(kind, reason, attempt=attempt)}

    async def _weigh(self, day: str, st: Mapping[str, Any], ref: str, turns: list[Any],
                     since: datetime) -> tuple[Optional[tuple[str, str]], Optional[int]]:
        """((cause, reason) when this evidence does not count or None, how much output the named command gave)."""
        lists = [_loads(r["receipts"]) for r in turns]
        receipts = [x for found in lists if isinstance(found, list) for x in found]
        own = lv.chain_ids(day, st["pr"]) | {str(r["correlation_id"]) for r in turns if r["correlation_id"]}
        if not ref:
            return ("evidence_none", "it named no evidence"), None
        named, chars = lv.evidence_id(ref), None
        if named is None:
            chars = lv.command_receipt(ref, receipts)
            if not chars:
                return lv.refused_command(ref, receipts if any(isinstance(x, list) for x in lists) else None), None
            if lv.own_record(ref, own):
                return OWN, chars
            if lv.reads_nothing(ref):
                return ("evidence_no_table", "its query reads no table"), chars
            act = lv.opened_act(ref)
            if act is None:
                return None, chars
            named = ("act", act)
        kind, ident = named
        found = await self._desk._sql("fetchrow", EVIDENCE_SQL[kind], ident)
        row = dict(found) if found is not None else None
        if lv.own_record(ident, own) or (row is not None and row.get("source_kind") in ("letter_chore", "day_letter")):
            return OWN, None
        return lv.id_refusal(ident, row, merged_at=st["merged_at"], since=since, receipts=receipts, chain=own), chars


__all__ = ["ACT_EXISTS_SQL", "EVIDENCE_SQL", "LetterVerifyDesk", "docker_time", "read_files", "read_pull", "run_command"]
