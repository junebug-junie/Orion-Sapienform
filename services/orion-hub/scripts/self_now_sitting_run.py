"""Runs the turns of a "Who am I now?" sitting and of its second reading, one saved step at a time.

Spec: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, Rev 11. Called from CuriosityInvestigation inside
the durable run's one turn. No step decides anything for Orion: an unclear reply is asked once more and then the attempt
fails, so the run (or a later one) asks again.

A sitting: write -> choose between the earlier answer and this one -> mark what it rests on -> decide about a fact a
record says differently. A sitting with no earlier answer of its kind ends as a draft, and a run of its own, at least six
hours later, asks Orion to read it again.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional, TypeVar
from zoneinfo import ZoneInfo

from orion.curiosity import self_now_sitting as st
from orion.curiosity.self_inquiry import (
    SELF_CONCEPT_ID,
    SELF_DEFINITION_EVIDENCE_CAP,
    SELF_DEFINITION_PRODUCER,
    SELF_DEFINITION_TEXT_CAP,
    accept_fit_text,
)
from orion.curiosity.self_inquiry_prompt import build_answer_fit_prompt
from orion.curiosity.self_now import (
    UnclearReply,
    choose_prompt,
    decide_prompt,
    mark_prompt,
    read_choice,
    read_decision,
    read_marks,
    read_yes_no,
    records_from_json,
    reread_prompt,
    without_words,
    write_prompt,
)
from orion.curiosity.self_now_gather import REAFFIRM_SELF_DEFINITION_SQL, taken_back_since
from orion.schemas.self_concept_history import SelfConceptHistoryV1

logger = logging.getLogger("orion-hub.self_now_sitting")

#: (step name, the whole prompt) -> the reply. Raises when there is none.
Ask = Callable[[str, str], Awaitable[str]]
#: Publishes the row and returns only once it is in the table. Raises when it is not.
Publish = Callable[[SelfConceptHistoryV1], Awaitable[None]]
T = TypeVar("T")

#: The brief's prompt for these runs. Hub builds the real turns from the row, so the brief carries no text of Orion's.
SITTING_PROMPT = "self.now sitting: Hub builds each turn from self_now_sitting"
REREAD_PROMPT = "self.now second reading: Hub builds the turn from self_now_sitting"

ENTRY_PREFIX = "self-definition:"
_ZONE = ZoneInfo("America/Denver")
#: change_note marks a self.now row for every reader. These are Hub's words, and change_note_by says so.
FIRST_NOTE = "First answer of the sitting that is told as a story. Accepted by Orion at a second reading."
MOVED_NOTE = "Orion wrote this one before seeing the earlier answer, and then chose it."

CHANGED_NOTE = "Orion chose this one over the earlier answer, and then changed its words because a record said a fact differently."


def is_sitting_prompt(prompt: Optional[str]) -> bool:
    return prompt in (SITTING_PROMPT, REREAD_PROMPT)


def _day(at: datetime) -> str:
    return (at if at.tzinfo else at.replace(tzinfo=timezone.utc)).astimezone(_ZONE).date().isoformat()


def _changed(status: Any) -> bool:
    """asyncpg's "UPDATE n"."""
    return not str(status or "").endswith(" 0")


class SelfNowSittings:
    def __init__(self, *, pool: Any, publish: Publish, ask: Ask, clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 felt: bool = False):
        """``felt`` (FELT_IN_STORY): the sharper question about what the answer rests on. "None" is then a full answer and the answer stands."""
        self._pool, self._publish, self._ask, self._clock, self._felt = pool, publish, ask, clock, felt

    async def _row(self, sql: str, *args: Any) -> Optional[Mapping[str, Any]]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(sql, *args)
        return dict(rows[0]) if rows else None

    async def _run(self, sql: str, *args: Any) -> bool:
        async with self._pool.acquire() as conn:
            return _changed(await conn.execute(sql, *args))

    async def _sitting(self, run_id: str) -> Mapping[str, Any]:
        row = await self._row(st.READ_SITTING_SQL, run_id)
        if row is None:
            raise RuntimeError("self_now_sitting_row_missing")
        return row

    async def _reply(self, run_id: str, step: str, prompt: str) -> str:
        """Orion's reply, kept whole before anything is read from it. The first text has a column of its own."""
        reply = await self._ask(step, prompt)
        await self._run(st.SAVE_REPLY_SQL, run_id, st.MARK_MISSING if step == st.MARK and self._felt else step, self._clock(), reply)
        return reply

    async def _asked_missing(self, run_id: str) -> bool:
        """Did the marks answer the sharper question? What was asked then, not what the switch says now."""
        row = await self._row(st.ASKED_MISSING_SQL, run_id)
        return bool(row and row["missing"])

    async def _story(self, row: Mapping[str, Any]) -> tuple[str, bool]:
        """(the stored text for a new prompt, whether words are out of it because Orion took them back since)."""
        records = records_from_json(st.jsonb(row["story_refs"]))
        async with self._pool.acquire() as conn:
            gone = await taken_back_since(conn.fetch, (r.ref for r in records))
        return without_words(row["story_text"], records, gone), bool(gone)

    async def _until_clear(self, run_id: str, step: str, prompt: str, read: Callable[[str], T]) -> T:
        try:
            return read(await self._reply(run_id, step, prompt))
        except UnclearReply as exc:
            logger.info("self_now_reply_unclear step=%s reason=%s -- asking once more", step, exc)
        return read(await self._reply(run_id, step, prompt))

    # --- the sitting -----------------------------------------------------------

    async def sit(self, run_id: str) -> str:
        """Every step that is not saved yet, then the end. Returns one line on how it ended, without Orion's words."""
        row = await self._sitting(run_id)
        while row["finished_at"] is None:
            await self._next_step(run_id, row)
            row = await self._sitting(run_id)
        return f"self.now sitting {run_id}: {row['draft_state'] or ''} {row['outcome'] or ''}".strip()

    async def _next_step(self, run_id: str, row: Mapping[str, Any]) -> None:
        if row["written_text"] is None:
            await self._run(st.SAVE_WRITTEN_SQL, run_id, await self._ask("write", write_prompt((await self._story(row))[0])))
        elif row["answer_text"] is None:
            await self._run(st.SAVE_ANSWER_SQL, run_id, await self._fit(run_id, row["changed_text"] or row["written_text"]))
        elif row["choice"] is None:
            await self._choose(run_id, row)
        elif row["choice"] == "neither":
            await self._finish(run_id, st.REFUSED, "orion_chose_neither", draft_state=st.NOT_CHOSEN)
        elif row["choice"] == "earlier":
            await self._keep_earlier(run_id, row)
        elif row["rests_on"] is None:
            await self._mark(run_id, row)
        elif st.jsonb(row["disagreements"]) and row["decision"] is None:
            await self._decide(run_id, row)
        elif not st.jsonb(row["rests_on"]) and not await self._asked_missing(run_id):
            await self._finish(run_id, st.REFUSED, "rests_on_no_record_that_was_shown", draft_state=st.UNSUPPORTED)
        elif row["choice"] == "first":
            now = self._clock()
            await self._run(st.HOLD_DRAFT_SQL, run_id, now, now + st.REREAD_AFTER)
            logger.info("self_now_draft_held run=%s due=%s", run_id, (now + st.REREAD_AFTER).isoformat())
        else:
            entry_id = await self._store(row, note=CHANGED_NOTE if row["decision"] == "change" else MOVED_NOTE)
            await self._finish(run_id, st.STORED, None, entry_id=entry_id)

    async def _finish(self, run_id: str, outcome: str, reason: Optional[str], *, entry_id: Optional[str] = None,
                      draft_state: Optional[str] = None) -> None:
        await self._run(st.FINISH_SITTING_SQL, run_id, self._clock(), outcome, reason, entry_id, draft_state)
        logger.info("self_now_sitting_ended run=%s outcome=%s reason=%s entry=%s", run_id, outcome, reason, entry_id)

    async def _fit(self, run_id: str, text: str) -> str:
        """Orion's own shorter version when the answer is over what chat reads. A refused one leaves the whole text."""
        text = text.strip()
        if len(text) <= SELF_DEFINITION_TEXT_CAP:
            return text
        return accept_fit_text(await self._reply(run_id, "shorten", build_answer_fit_prompt(text)), text) or text

    async def _choose(self, run_id: str, row: Mapping[str, Any]) -> None:
        earlier = await self._row(st.EARLIER_ANSWER_SQL)
        if earlier is None:
            choice = "first"
        elif " ".join(str(earlier["content"]).split()) == " ".join(row["answer_text"].split()):
            choice = "earlier"  # the same words twice: the earlier one stands, and no copy of it is stored
        else:
            choice = await self._until_clear(
                run_id, "choose", choose_prompt(earlier["content"], _day(earlier["created_at"]), row["answer_text"]), read_choice)
        await self._run(st.SAVE_CHOICE_SQL, run_id, choice, earlier["entry_id"] if earlier else None)

    async def _keep_earlier(self, run_id: str, row: Mapping[str, Any]) -> None:
        stamped = await self._row(REAFFIRM_SELF_DEFINITION_SQL, self._clock(), run_id, row["prior_entry_id"])
        if stamped is None:  # Orion took it back, or a newer one came, while this sitting ran
            await self._finish(run_id, st.REFUSED, "earlier_answer_no_longer_current", draft_state=st.NOT_CHOSEN)
        else:
            await self._finish(run_id, st.REAFFIRMED, None, entry_id=row["prior_entry_id"], draft_state=st.NOT_CHOSEN)

    async def _mark(self, run_id: str, row: Mapping[str, Any]) -> None:
        records = records_from_json(st.jsonb(row["story_refs"]))
        text, _ = await self._story(row)
        rests, found = await self._until_clear(
            run_id, st.MARK, mark_prompt(row["answer_text"], text, felt=self._felt), lambda reply: read_marks(reply, records))
        await self._run(st.SAVE_MARKS_SQL, run_id, st.dumps(rests), st.dumps(found))

    async def _decide(self, run_id: str, row: Mapping[str, Any]) -> None:
        changed = await self._until_clear(
            run_id, "decide", decide_prompt(row["answer_text"], st.jsonb(row["disagreements"])),
            lambda reply: read_decision(reply, row["answer_text"]))
        if changed is None:
            await self._run(st.SAVE_KEEP_SQL, run_id)
        else:
            await self._run(st.SAVE_CHANGE_SQL, run_id, changed)

    async def _store(self, row: Mapping[str, Any], *, note: str) -> str:
        """Exactly one version per sitting: the row's key is the sitting's run id, and the writer never overwrites a key."""
        prior = row["prior_entry_id"]
        entry_id = f"{ENTRY_PREFIX}{row['run_id']}"
        async with self._pool.acquire() as conn:
            if await conn.fetchval("SELECT 1 FROM self_concept_history WHERE entry_id = $1", entry_id):
                return entry_id
            version = await conn.fetchval("SELECT coalesce(max(version), 0) + 1 FROM self_concept_history WHERE concept_id = $1",
                                          SELF_CONCEPT_ID)
        await self._publish(SelfConceptHistoryV1(
            entry_id=entry_id, concept_id=SELF_CONCEPT_ID, version=int(version), content=row["answer_text"],
            evidence_refs=st.jsonb(row["rests_on"])[: SELF_DEFINITION_EVIDENCE_CAP + 1], produced_by=SELF_DEFINITION_PRODUCER,
            prior_entry_id=prior, retest_outcome="moved" if prior else "no_prior", change_note=note, change_note_by="hub",
        ))
        return entry_id

    # --- the second reading ----------------------------------------------------

    async def reread(self, reread_run_id: str) -> str:
        """Orion reads the waiting draft again and says yes or no. Only their yes makes it an answer."""
        row = await self._row(st.READ_REREAD_SQL, reread_run_id)
        if row is None or row["draft_state"] != st.WAITING:
            return f"self.now second reading {reread_run_id}: nothing waits for it"
        run_id = row["run_id"]
        if row["reread_answer"] is None:
            marked = set(st.jsonb(row["rests_on"]))
            rests_on = [r for r in records_from_json(st.jsonb(row["story_refs"])) if r.ref in marked]
            text, taken_back = await self._story(row)
            prompt = reread_prompt(row["answer_text"], _day(row["finished_at"]), text, rests_on, felt=await self._asked_missing(run_id),
                                   taken_back=taken_back)
            yes = await self._until_clear(run_id, "reread", prompt, read_yes_no)
            await self._run(st.SAVE_REREAD_ANSWER_SQL, run_id, "yes" if yes else "no", self._clock())
            row = await self._sitting(run_id)
        if row["reread_answer"] == "yes":
            await self._run(st.ACCEPT_DRAFT_SQL, run_id, await self._store(row, note=FIRST_NOTE))
        else:
            await self._run(st.DECLINE_DRAFT_SQL, run_id)
        logger.info("self_now_draft_reread sitting=%s run=%s answer=%s", run_id, reread_run_id, row["reread_answer"])
        return f"self.now second reading {reread_run_id}: {row['reread_answer']}"
