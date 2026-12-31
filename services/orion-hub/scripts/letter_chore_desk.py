"""What Hub keeps and checks for one fix picked from a written daily letter (orion/chores/letter_chore.py).

Prime asks ``status`` whether a written letter is still to be offered, and tells ``lived`` what happened (offered,
refused, never ran). ``IntentionDesk`` calls ``prepare`` before the order, ``taken`` after it and ``deliver`` when the
run is over. Every moment is written to ``temporal_self_event`` first and to the Redis string second: a moment that
was not stored is asked for again.

Only this process writes the Redis string, under one lock. The letter's text is read from ``orion_day_letter`` when
needed and is never stored here; a reason is checked for private names before any write.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional

from orion.chores import letter_chore as lc
from orion.chores.now_read import close_now, item_id, read_now
from orion.chores.turn import pull_coords, repo_name
from orion.dig.day_letter import MARKED_SQL, whole_letter
from orion.schemas.intention import INTENTION_CARRY_STEP_KEY, INTENTION_CARRY_TAG, intention_run_id
from scripts.chore_events import clean_reason, write_letter_chore_event

logger = logging.getLogger("orion-hub.letter_chore")

LATEST_SQL = ("SELECT max(letter_date) FROM orion_day_letter WHERE letter_date BETWEEN $1 AND $2 "
              "AND btrim(coalesce(note_md, '')) <> ''")
LETTER_SQL = f"SELECT letter_date, run_id, note_md, carry_forward_md, {MARKED_SQL} FROM orion_day_letter WHERE letter_date = $1"
# Every attempt of the carry turn: a retry resumes the first one's session and need not read a part twice.
RECEIPTS_SQL = ("SELECT correlation_id, run_artifact->'source_fetches' AS receipts FROM harness_turn_trace "
                "WHERE workflow = $1")
RUN_EVENTS_SQL = ("SELECT event, payload->'detail' AS detail FROM durable_resource_events WHERE run_id = $1 "
                  "AND event IN ('run.resource_granted', 'run.economy_held', 'run.waiting_resource', "
                  "'run.failed', 'run.cancelled') "
                  "ORDER BY generated_at, entry_id")


# The lasting record of what was offered and answered. The Redis string alone must not carry a no.
MOMENTS_SQL = ("SELECT payload_json->>'day' AS day, verdict, payload_json->>'pr_url' AS pr_url, "
               "payload_json->>'reason' AS reason, occurred_at, payload_json->>'merged_at' AS merged_at, "
               "payload_json->>'merge_commit_sha' AS merge_commit_sha, payload_json->>'evidence' AS evidence, payload_json->>'cause' AS cause, "
               "payload_json->>'act_id' AS act_id, payload_json->>'looked_at' AS looked_at, (payload_json->>'attempt')::int AS attempt, "
               "(payload_json->>'pr_number')::int AS pr_number, (payload_json->>'result_chars')::int AS result_chars FROM temporal_self_event "
               "WHERE source_kind = 'letter_chore' AND source_table = 'hub' AND occurred_at >= $1 ORDER BY occurred_at, event_id")
MOMENTS_DAYS = lc.KEEP_DAYS  # a pull request may wait weeks for its merge, and its check up to 14 days more
ENDED_REASON = "the run got a GPU, and its reply was never delivered"
LET_GO_REASON = "Prime let it go before it ran"
LET_GO_RUNNING_REASON = "Prime let it go while it ran"


class LetterChoreUnavailable(RuntimeError):
    """A store could not be read or written. Ask again later; it says nothing about Prime's answer."""


class LetterChoreInvalid(ValueError):
    """The day is not a letter this moment can be about."""


async def fetch_letter(conn: Any, ref: str) -> Optional[dict[str, Any]]:
    """The row the order is built from (orion/prime/intention_sources/letter_chore.py ``adapt``)."""
    day = lc.letter_day(ref)
    row = await conn.fetchrow(LETTER_SQL, date.fromisoformat(day)) if day is not None else None
    return dict(row) if row is not None else None


def _loads(value: Any) -> Any:
    return json.loads(value) if isinstance(value, (str, bytes)) else value


async def fetch_named_pull(url: str) -> Optional[dict[str, Any]]:
    """GitHub's record of the pull request a reply names. None when GitHub says there is none; raises when unread."""
    from scripts.chore_routes import _token, fetch_pull

    coords, token = pull_coords(url), _token()
    if coords is None or not token:
        raise LetterChoreUnavailable("the pull request is unread: no GitHub token" if coords else "not a pull request link")
    try:
        status, body = await fetch_pull(*coords, token)
    except Exception as exc:  # noqa: BLE001 -- timeout, DNS, reset
        raise LetterChoreUnavailable(f"the pull request is unread: {type(exc).__name__}") from exc
    if status == 404:
        return None
    if status != 200 or not isinstance(body, dict):
        raise LetterChoreUnavailable(f"the pull request is unread: http {status}")
    return body


class LetterChoreDesk:
    def __init__(self, *, pool_provider: Callable[[], Any], redis_provider: Callable[[], Any], durable_runs_url: str = "",
                 clock: Optional[Callable[[], datetime]] = None, event_writer: Optional[Callable[..., bool]] = None,
                 hashes_loader: Optional[Callable[[], set[str]]] = None, http: Any = None,
                 named_pull: Callable[[str], Awaitable[Optional[dict[str, Any]]]] = fetch_named_pull, **verify: Any) -> None:
        from scripts.letter_verify_desk import LetterVerifyDesk

        self._pool_provider = pool_provider
        self._redis_provider = redis_provider
        self._url = durable_runs_url
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._event_writer = event_writer
        self._hashes_loader = hashes_loader
        self._http = http
        self._named_pull = named_pull
        self._lock = asyncio.Lock()
        # Held from reading how a letter stands to storing its end, so two answers cannot both end it.
        self._end_lock = asyncio.Lock()
        # The live check of a fix once its pull request is merged.
        self.verify = LetterVerifyDesk(self, **verify)

    # --- stores ---------------------------------------------------------------------------------

    async def _sql(self, method: str, sql: str, *args: Any) -> Any:
        pool = self._pool_provider()
        if pool is None:
            raise LetterChoreUnavailable("postgres_pool_unavailable")
        try:
            async with pool.acquire() as conn:
                return await getattr(conn, method)(sql, *args)
        except Exception as exc:  # noqa: BLE001 -- DB down
            raise LetterChoreUnavailable(f"store: {type(exc).__name__}") from exc

    async def _load(self) -> dict[str, Any]:
        try:
            return lc.progress_from_raw(await self._redis_provider().get(lc.PROGRESS_KEY))
        except Exception as exc:  # noqa: BLE001 -- a down bus (or none) is not an empty history
            raise LetterChoreUnavailable(f"letter progress unread: {type(exc).__name__}") from exc

    async def moments(self) -> list[dict[str, Any]]:
        """Every stored moment of a letter fix and of its check, oldest first."""
        rows = await self._sql("fetch", MOMENTS_SQL, self._clock() - timedelta(days=MOMENTS_DAYS))
        return [dict(row) for row in rows if row["day"]]

    async def _known(self, rows: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
        """The Redis string with every stored moment put back in. The string can be lost; the rows are the record."""
        progress = await self._load()
        for row in rows if rows is not None else await self.moments():
            if row["verdict"] in lc.VERDICTS:
                progress = lc.note(progress, row["day"], verdict=row["verdict"], pr=row["pr_url"], reason=row["reason"])
        return progress

    async def _note(self, day: str, *, verdict: Optional[str] = None, **facts: Any) -> None:
        async with self._lock:
            progress = lc.note(await self._load(), day, verdict=verdict, **facts)
            try:
                await self._redis_provider().set(lc.PROGRESS_KEY, lc.dump_progress(progress))
            except Exception as exc:  # noqa: BLE001
                raise LetterChoreUnavailable(f"letter progress unwritten: {type(exc).__name__}") from exc

    async def _event(self, day: str, verdict: str, facts: Mapping[str, Any], *, at: Optional[datetime] = None) -> None:
        wrote = await asyncio.to_thread(
            write_letter_chore_event, day=day, verdict=verdict, occurred_at=at or self._clock(), facts=facts,
            writer=self._event_writer, hashes_loader=self._hashes_loader)
        if not wrote:
            raise LetterChoreUnavailable(f"the {verdict} moment was not stored")

    async def _letter(self, day: str) -> Optional[tuple[str, str]]:
        row = await self._sql("fetchrow", LETTER_SQL, date.fromisoformat(day))
        if row is None or not str(row["note_md"] or "").strip():
            return None
        return str(row["note_md"]), str(row["carry_forward_md"] or "")

    def clean(self, text: Optional[str]) -> str:
        """Another service's words, with private names taken out, before they are logged or stored."""
        return clean_reason(text, hashes_loader=self._hashes_loader)

    # --- Prime's questions ----------------------------------------------------------------------

    async def status(self) -> dict[str, Any]:
        """The latest written letter of the last 48 hours, what already happened, and the one live check to offer.
        ``error`` means: offer nothing. A check that cannot be worked out never stops the offer of a fix."""
        try:
            found = await self._sql("fetchval", LATEST_SQL, *lc.offer_window(self._clock()))
            rows = await self.moments()
            progress = await self._known(rows)
        except LetterChoreUnavailable as exc:
            return {"day": None, "error": str(exc)}
        try:
            check = await self.verify.status(rows, progress)
        except Exception as exc:  # noqa: BLE001
            logger.warning("letter_verify_status_failed err=%s: %s", type(exc).__name__, exc)
            check = None
        return {"day": found.isoformat() if found is not None else None, "error": None, "verify": check,
                **{k: progress[k] for k in ("offered_days", "refused_days", "taken_days")},
                "states": {day: card.get("state") for day, card in progress["letters"].items()}}

    async def lived(self, verb: str, day: str, *, concern_id: Optional[str] = None,
                    seated: Optional[bool] = None, let_go: bool = False) -> dict[str, Any]:
        """Store one moment Prime saw. A day already offered stays valid after the 48 hours, for its answer."""
        if lc.letter_day(lc.event_ref(day)) is None:
            raise LetterChoreInvalid(f"not a letter date: {day!r}")
        progress = await self._known()
        known = day in progress["offered_days"] or day in progress["taken_days"]
        if not (known and verb != "offered") and not (
                lc.in_offer_window(day, self._clock()) and await self._letter(day) is not None):
            raise LetterChoreInvalid(f"no letter written for {day} in the last 48 hours")
        if verb == "never_ran":
            async with self._end_lock:
                return await self._never_ran(day, lc.card_of(await self._known(), day), let_go=let_go)
        facts = {"concern_id": concern_id or lc.concern_id_for(day), "seated": seated if verb == "offered" else None}
        await self._event(day, verb, facts)
        await self._note(day, verdict=verb)
        return {"stored": True}

    async def _never_ran(self, day: str, card: dict[str, Any], *, let_go: bool = False) -> dict[str, Any]:
        """Prime's run ended with no delivered reply. Its own events say whether it ever got a GPU: if not, it never ran;
        if it did, the letter ends unclear, so no letter stays "taken" for good. A letter that already ended keeps its end."""
        if card.get("state") == "never_ran":
            return {"stored": True, "ran": False, "reason": card.get("reason") or ""}
        if lc.settled_kind(card) is not None:
            return {"stored": False, "ran": True}
        run_id = intention_run_id(lc.concern_id_for(day))
        rows = await self._sql("fetch", RUN_EVENTS_SQL, run_id)
        events = [{"event": r["event"], "detail": _loads(r["detail"])} for r in rows]
        reason = lc.never_ran_reason(events)
        if reason is None:
            ended = LET_GO_RUNNING_REASON if let_go else ENDED_REASON
            await self._event(day, "unclear", {"concern_id": lc.concern_id_for(day), "act_id": card.get("act_id"),
                                               "run_id": run_id, "reason": ended,
                                               "cause": lc.no_reply_cause(events, let_go=let_go)})
            await self._note(day, verdict="unclear", reason=ended)
            await self._close_now(day, card, [])
            return {"stored": False, "ran": True}
        facts = {"concern_id": lc.concern_id_for(day), "act_id": card.get("act_id"), "run_id": run_id,
                 "reason": LET_GO_REASON if let_go else clean_reason(reason, hashes_loader=self._hashes_loader),
                 "cause": lc.no_reply_cause(events, let_go=let_go)}
        await self._event(day, "never_ran", facts)
        await self._note(day, verdict="never_ran", reason=facts["reason"])
        await self._close_now(day, card, [])
        return {"stored": True, "ran": False, "reason": facts["reason"]}

    # --- the order ------------------------------------------------------------------------------

    async def prepare(self, order: Any, src: Any) -> Any:
        """The source with up to three experiences of the now added to its prompt. The now that was shown is stored
        before the order goes out, so the turn's cites can close it after a restart. A failed read adds nothing."""
        day = src.route_target
        card = lc.card_of(await self._load(), day)
        if not card.get("now_shown_id"):
            now = await asyncio.to_thread(read_now, self._url, citing_ref=self._ref(day), what=f"letter={day}", http=self._http)
            items = [i for i in (now or {}).get("items", []) if item_id(i)][: lc.NOW_ITEMS]
            card = {"now_shown_id": str((now or {}).get("shown_id") or "") or None,
                    "shown_event_ids": [item_id(i) for i in items],
                    "shown_labels": [str(i.get("label") or "") for i in items]}
        await self._note(day, act_id=order.prime_act_id, run_id=order.run_id, correlation_id=order.correlation_id,
                         **{k: card.get(k) for k in ("now_shown_id", "shown_event_ids", "shown_labels")})
        block = lc.now_block(card.get("shown_event_ids") or [], card.get("shown_labels") or [])
        return src.model_copy(update={"prompt": f"{src.prompt}{block}"})

    async def taken(self, order: Any, day: str, *, at: Optional[datetime] = None) -> None:
        """The run is registered. A miss is logged and written again at delivery: the order stands."""
        try:
            await self._note(day, verdict="taken", act_id=order.prime_act_id, run_id=order.run_id)
            await self._event(day, "taken", self._ids(order, day), at=at)
        except LetterChoreUnavailable as exc:
            logger.warning("letter_chore_taken_unwritten run=%s day=%s err=%s", order.run_id, day, exc)

    @staticmethod
    def _ids(order: Any, day: str) -> dict[str, Any]:
        return {"concern_id": lc.concern_id_for(day), "act_id": getattr(order, "prime_act_id", None), "run_id": order.run_id}

    @staticmethod
    def _ref(day: str) -> str:
        return f"durable_run:{intention_run_id(lc.concern_id_for(day))}"

    # --- the delivery ---------------------------------------------------------------------------

    async def deliver(self, req: Any, run: Mapping[str, Any], *, ordered_at: Optional[datetime] = None) -> dict[str, Any]:
        """``{"detail"}`` when the verdict is stored, ``{"not_ready"}`` while the turn's record is not there yet."""
        async with self._end_lock:
            return await self._deliver(req, run, ordered_at=ordered_at)

    async def _deliver(self, req: Any, run: Mapping[str, Any], *, ordered_at: Optional[datetime]) -> dict[str, Any]:
        day = req.route_target
        progress = await self._known()
        card = lc.card_of(progress, day)
        ended = lc.settled_kind(card)
        if ended is not None:
            return {"detail": lc.delivery_detail({"kind": ended, "url": card.get("pr"), "reason": card.get("reason")})}
        step = (run.get("harness_steps") or {}).get(INTENTION_CARRY_STEP_KEY) or {}
        text = str(step.get("text") or "")
        letter = await self._letter(day)
        if letter is None:
            raise LetterChoreInvalid(f"the letter of {day} is gone")
        rows = await self._sql("fetch", RECEIPTS_SQL, f"{INTENTION_CARRY_TAG}:{req.concern_id}")
        turn = step.get("turn_correlation_id")
        # The reply's own turn must be recorded. An earlier attempt's row alone would judge the reply too soon.
        if not rows or (turn and not any(str(r["correlation_id"]) == str(turn) for r in rows)):
            return {"not_ready": "the turn's own record is not stored yet"}
        lengths = lc.part_lengths(date.fromisoformat(day), whole_letter(*letter))
        lists = [found for r in rows if isinstance(found := _loads(r["receipts"]), list)]
        receipts = [x for found in lists for x in found]
        ran = lc.parts_ran(receipts, day, lengths) if lists else None
        read = lc.parts_read(receipts, day, lengths)
        verdict = lc.judge(lc.with_cut_short(lc.read_reply(text, repo=repo_name()), step), parts=len(lengths), read=read, ran=ran,
                           sized=lc.has_lengths(receipts))
        if verdict["kind"] == "review":
            # Unread is asked again later, never guessed: a link alone does not show that this run opened it.
            not_ours = lc.pull_not_from_run(await self._named_pull(verdict["url"]), day=day, ordered_at=ordered_at)
            if not_ours:
                verdict = {"kind": "unclear", "cause": not_ours[0], "reason": not_ours[1], "named": verdict["url"]}
        if verdict.get("reason"):
            verdict["reason"] = clean_reason(verdict["reason"], hashes_loader=self._hashes_loader)[: lc.REASON_CAP]
        facts = {"concern_id": req.concern_id, "act_id": card.get("act_id"), "run_id": req.run_id,
                 "pr_url": verdict.get("url"), "reason": verdict.get("reason"),
                 "cause": verdict.get("cause"), "named_pr_url": verdict.get("named"), "note_md_chars": len(letter[0]), "carry_forward_chars": len(letter[1]),
                 "letter_parts": len(lengths), "letter_parts_ran": len(ran) if ran is not None else None, "letter_parts_read": len(read)}
        if day not in progress["taken_days"]:
            await self._note(day, verdict="taken")
        # The same row again is a no-op, so a yes whose row was lost gets it here.
        await self._event(day, "taken", facts={k: facts[k] for k in ("concern_id", "act_id", "run_id")}, at=ordered_at)
        await self._event(day, verdict["kind"], facts)
        await self._note(day, verdict=verdict["kind"], pr=verdict.get("url"), reason=verdict.get("reason"))
        await self._close_now(day, card, lc.cited(text, card.get("shown_event_ids") or []))
        logger.info("letter_chore_delivered day=%s run=%s verdict=%s cause=%s parts=%s ran=%s read=%s", day, req.run_id,
                    verdict["kind"], verdict.get("cause"), len(lengths), facts["letter_parts_ran"], len(read))
        return {"detail": lc.delivery_detail(verdict)}

    async def _close_now(self, day: str, card: Mapping[str, Any], cites: list[str]) -> None:
        """Close the now this turn was shown. No cite is an honest close. Best effort: the verdict is already stored."""
        shown = card.get("now_shown_id")
        if not shown or card.get("now_closed"):
            return
        kept, status = await asyncio.to_thread(
            close_now, self._url, shown_id=shown, shown_event_ids=list(card.get("shown_event_ids") or []), cites=cites,
            citing_ref=self._ref(day), what=f"letter={day}", http=self._http)
        logger.info("letter_chore_now_closed day=%s shown_id=%s cites=%s use_status=%s", day, shown, len(kept), status)
        if status == 200:
            try:
                await self._note(day, now_closed=True)
            except LetterChoreUnavailable:
                logger.warning("letter_chore_now_close_unnoted day=%s", day)


__all__ = ["LetterChoreDesk", "LetterChoreInvalid", "LetterChoreUnavailable", "fetch_letter"]
