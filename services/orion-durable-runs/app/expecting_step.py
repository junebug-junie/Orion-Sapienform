"""The guesses of a ``mind.understanding`` run: three steps after its picture is stored (understanding_graph.py).

expect_menu -> resource_request -> resource_wait -> expect -> place_guesses -> finish

* ``expect_menu`` asks orion-prediction what can be guessed about, and writes both prompts into the checkpoint.
* The shared resource steps then get a hold of its own, on the same background route. It waits EXPECT_DEADLINE at most.
* ``expect`` asks the model twice, with the picture and without it, and once more where a reason and its word disagree. What will be
  placed goes into the checkpoint before anything is sent, so a run that is killed and resumed places one set.
* ``place_guesses`` sends that set. Its ids come from the run and the thing, so sending it twice stores it once.

The picture is stored already. So nothing here can fail the run or hold up the next picture: whatever goes wrong ends as an outcome
with a reason, in the run's last event and in the log. Only an operator's pause or cancel goes through."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable, Mapping, Optional

from langgraph.errors import GraphBubbleUp

from app.admitted_graph import AdmissionDeps, HoldLost, HoldRecalled, RunControlPending, WorkflowDeadline, taken_back
from orion.expecting.prompt import Guesses, GuessReplyError, better, choose, guess_prompt, read_guesses, rows_to_place
from orion.schemas.expecting import ExpectationMenuItemV1, MindExpectationV1
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.understanding import UnderstandingClaimV1

logger = logging.getLogger("orion-durable-runs.expecting")

EXPECTING_VERB = "mind_expecting_v1"
EXPECT_DEADLINE = timedelta(minutes=10)
CALL_TIMEOUT_SEC = 90.0
ALL_CALLS_TIMEOUT_SEC = 300.0
MENU_FRESH = timedelta(minutes=30)  # a guess that is sent later than this could be about something that is over already
PLACE_TRIES = 3
PLACE_WAIT_SEC = 2.0

_AGAIN = """

Your last answer contradicted itself for {things}: the reason ended one way, and the word said the opposite. Answer again for every thing on the list, and let the word say what the reason says."""


@dataclass(frozen=True)
class ExpectingDeps:
    """``menu``: the time and the picture's words -> what can be guessed about. ``read``: version id -> its claims, their root ids, the
    root ids an open guess names, and when the last chat turn was."""

    menu: Callable[[datetime, str], Awaitable[list[ExpectationMenuItemV1]]]
    read: Callable[[str, datetime], Awaitable[tuple[list[UnderstandingClaimV1], dict[str, str], set[str], Optional[datetime]]]]
    ask: Callable[..., Awaitable[dict[str, str]]]
    place: Callable[[list[MindExpectationV1]], Awaitable[dict[str, Any]]]


def expecting_now(state: Mapping[str, Any]) -> bool:
    """Is this run past its picture, in the steps of this module?"""
    return bool((state.get("expect") or {}).get("items"))


def expecting_started(state: Mapping[str, Any]) -> bool:
    """Its picture is stored, so from here on no deadline fails the run."""
    return bool(state.get("expect"))


def expecting_detail(state: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """For the run's last event. No words of a claim or a guess: this goes on the bus."""
    got = state.get("expect")
    return {k: v for k, v in got.items() if k in _COUNTS} if got else None


_COUNTS = ("outcome", "why", "menu", "asked", "as_usual", "unread", "word_from_reason", "plain_asked", "plain_unread",
           "plain_word_from_reason", "word_from_reason_ids", "contradicted", "contradicted_left",
           "chosen", "placed", "compared")


def _said(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:200]


def expecting_nodes(deps: Optional[ExpectingDeps], admission: AdmissionDeps, *, resource_request, resource_wait):
    """The three steps, and the two shared resource steps made safe for them. ``deps`` None: switched off."""

    def ended(state: Mapping[str, Any], outcome: str, why: str = "", **more: Any) -> dict[str, Any]:
        got = {k: v for k, v in (state.get("expect") or {}).items() if k in _COUNTS}
        logger.info("understanding_expecting run=%s outcome=%s %s", state["run_id"], outcome, why)
        return {"expect": {**got, "outcome": outcome, **({"why": why[:300]} if why else {}), **more}, "status": "running", "last_error": None}

    async def no_seat(state: Mapping[str, Any], outcome: str, why: str) -> dict[str, Any]:
        try:
            released = await admission.release(dict(state), "expect_ended")
        except Exception as exc:  # noqa: BLE001 -- the pool ends a hold nobody keeps alive
            released, why = {"lease": None, "hold": None}, f"{why}; the seat was not given back: {_said(exc)}"
        return {**released, **ended(state, outcome, why)}

    def late(state: Mapping[str, Any]) -> bool:
        deadline = (state.get("admission") or {}).get("deadline_at")
        return bool(deadline) and admission.now() >= datetime.fromisoformat(deadline)

    async def expect_menu(state) -> dict:
        version_id = (state.get("result") or {}).get("version_id")
        if deps is None:
            return ended(state, "off")
        if not version_id:
            return ended(state, "no_new_picture")
        at = admission.now()
        try:
            claims, roots, taken, last_turn = await deps.read(version_id, at)
            items = await deps.menu(at, "\n".join(c.claim_text for c in claims))
        except Exception as exc:  # noqa: BLE001
            return ended(state, "no_menu", _said(exc))
        if not items:
            return ended(state, "no_menu", "nothing to guess about")
        return {"status": "running", "attempt": 0, "last_error": None, "lease": None, "hold": None,
                "admission": {**(state.get("admission") or {}), "deadline_at": (at + EXPECT_DEADLINE).isoformat()},
                "expect": {"menu": len(items), "at": at.isoformat(), "items": [i.model_dump(mode="json") for i in items],
                           "claims": [c.model_dump(mode="json") for c in claims], "roots": roots, "taken": sorted(taken),
                           "prompts": {k: guess_prompt(items, at=at, last_message=last_turn, claims=c) for k, c in (("with", claims), ("without", None))}}}

    def safely(node):
        """A resource step of this phase. Past its own short deadline, or refused, the run goes on without guesses."""
        async def step(state) -> dict:
            if not expecting_now(state):
                return await node(state)
            if late(state):
                return await no_seat(state, "no_seat", "no GPU seat in time")
            try:
                update = await node(state)
            except (GraphBubbleUp, RunControlPending):  # the wait itself, and an operator's word
                raise
            except Exception as exc:  # noqa: BLE001
                return await no_seat(state, "no_seat", _said(exc))
            if update.get("status") == "failed":
                return await no_seat({**state, **update}, "no_seat", str(update.get("last_error") or "the pool said no"))
            return update
        return step

    async def expect(state) -> dict:
        got = state["expect"]
        items = [ExpectationMenuItemV1.model_validate(i) for i in got["items"]]
        claims = [UnderstandingClaimV1.model_validate(c) for c in got["claims"]]

        async def operation(held: dict[str, Any]) -> dict[str, Any]:
            lease = GpuLeaseRefV1.model_validate({k: held["lease"][k] for k in ("lease_id", "generation", "role", "holder")})
            models: set[str] = set()

            async def ask(prompt: str) -> str:
                reply = await deps.ask(EXPECTING_VERB, {"expecting_prompt": prompt}, state["brief"]["llm_route"], gpu_lease=lease,
                                       timeout_sec=CALL_TIMEOUT_SEC, user_text="Say what is more or less likely than usual.")
                models.add(reply["model"])
                return reply["text"]

            async def guesses(which: str) -> tuple[Guesses, int]:
                """(what it says, how many answers contradicted themselves the first time)."""
                first = read_guesses(await ask(got["prompts"][which]), items, claims if which == "with" else ())
                if not first.contradicting:
                    return first, 0
                things = ", ".join(f"X{n}" for n, i in enumerate(items, 1) if first.by_key[i.key].contradicts)
                try:
                    second = read_guesses(await ask(got["prompts"][which] + _AGAIN.format(things=things)), items, claims if which == "with" else ())
                except GuessReplyError:  # asked once, and no more: what contradicts itself says nothing
                    return first, first.contradicting
                return better(first, second), first.contradicting

            shown, was = await guesses("with")
            plain: Optional[Guesses] = None
            why, unread = "", None
            try:
                plain, plain_was = await guesses("without")
                was += plain_was
            except GuessReplyError as exc:  # the guess stands. It has nothing to be compared with
                why, unread = f"no comparison: {exc}", len(items)
            if len(models) > 1:
                plain, why = None, "no comparison: two models answered"
            return {"shown": shown, "plain": plain, "was": was, "why": why, "unread": unread}

        waiting = {"status": "waiting_resource"}
        try:
            said = await admission.execute({**state, "node_timeout_sec": ALL_CALLS_TIMEOUT_SEC}, operation)
        except RunControlPending:
            raise
        except HoldRecalled:
            return {**waiting, "lease": None, "hold": None}
        except HoldLost as exc:  # the pool keeps the run's place, and this phase's deadline ends the waiting
            update = await taken_back(admission, dict(state), exc.release_reason, _said(exc), waiting)
            return update if update.get("status") != "failed" else await no_seat({**state, **update}, "no_seat", str(update["last_error"]))
        except (WorkflowDeadline, TimeoutError) as exc:
            return await no_seat(state, "out_of_time", _said(exc))
        except GuessReplyError as exc:
            return await no_seat(state, "bad_reply", str(exc))
        except Exception as exc:  # noqa: BLE001 -- one try: the next picture brings the next guesses
            return await no_seat(state, "call_failed", _said(exc))
        shown, plain = said["shown"], said["plain"]
        sides = [g for g in (shown, plain) if g is not None]
        left = sum(g.contradicting for g in sides)
        shown, plain = shown.settled(), plain.settled() if plain else None
        chosen = choose(shown, items, got["roots"], got["taken"])
        rows = rows_to_place(chosen, items, shown, plain, run_id=state["run_id"], version_id=state["result"]["version_id"],
                             roots=got["roots"], at=admission.now())
        counts = dict(asked=len(items), as_usual=sum(g.word == "as usual" and not g.unread for g in shown.by_key.values()),
                      unread=shown.unread, word_from_reason=shown.from_reason,
                      # The reply without the picture has its own counts. One that could not be read at all is unread
                      # throughout. One by another model is not compared, so it was not asked.
                      plain_asked=len(items) if plain or said["unread"] else 0, plain_unread=said["unread"] if said["unread"] is not None else plain.unread if plain else 0,
                      plain_word_from_reason=plain.from_reason if plain else 0,
                      word_from_reason_ids=[r.expectation_id for r in rows if (shown if r.with_picture else plain).by_key[r.item.key].from_reason],
                      contradicted=said["was"], contradicted_left=left, chosen=len(chosen))
        done = await no_seat(state, "nothing_to_say" if not rows else "chosen", said["why"])
        # Without its items the phase is over; the rows are in the checkpoint before the first of them is sent.
        return {**done, "expect": {**done["expect"], **counts, "at": got["at"], "rows": [r.model_dump(mode="json") for r in rows]}}

    async def place_guesses(state) -> dict:
        got = state["expect"]
        rows = [MindExpectationV1.model_validate(r) for r in got.get("rows") or ()]
        if not rows:
            return {"status": "running"}
        if deps is None:
            return ended(state, "off", "switched off since it was asked")
        if admission.now() - datetime.fromisoformat(got["at"]) > MENU_FRESH:
            return ended(state, "late", "the run came back too long after its menu")
        for n in range(1, PLACE_TRIES + 1):
            try:
                stored = await deps.place(rows)
                ids = set(stored["expectation_ids"])
                break
            except Exception as exc:  # noqa: BLE001
                if n == PLACE_TRIES:
                    return ended(state, "place_failed", _said(exc))
                await asyncio.sleep(PLACE_WAIT_SEC * n)
        placed, compared = (sum(r.with_picture is side for r in rows if r.expectation_id in ids) for side in (True, False))
        return ended(state, "placed" if placed else "refused", str(stored.get("refused") or ""), placed=placed, compared=compared)

    return expect_menu, safely(resource_request), safely(resource_wait), expect, place_guesses
