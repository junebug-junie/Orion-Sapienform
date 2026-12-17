"""Read the result of the attention winner test (issue #5221). The rules are orion/attention/win_report.py.

While the test runs, check that the queries still work. Prints totals only and never reads an arm:

    python -P services/orion-durable-runs/evals/attention_win_report.py --dry-run

After it ended (166 counted wins, or 45 days that count), once:

    ORION_BUS_URL=redis://<bus-host>:6379/0 python -P services/orion-durable-runs/evals/attention_win_report.py --final --out <dir>

--final refuses while the test runs, so nobody can look early. It stores the four descriptions of each win in
attention_win_offer.question2_choices (drawn once; a second run reads the stored draw), grades the moves with one local
model through cortex (verb attention_win_match), and writes <dir>/report.md. It holds the 27B's GPU seat while it grades,
behind all of Orion's own work, so it can wait for hours and can be sent away. Answers are kept in <dir>/grades.json, so a
second run goes on from there. Keep <dir> outside the repo.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncContextManager, AsyncIterator, Awaitable, Callable, Iterable, Mapping, Optional
from uuid import uuid4

sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parents[1]),
                str(Path(__file__).resolve().parent)]

from app.attention_win_offers import GAP_ROWS_SQL, LAST_ROW_SQL, PROVEN_SQL, READS_SQL  # noqa: E402
from attention_win_replay import literal  # noqa: E402
from orion.attention import win_offers as wo  # noqa: E402
from orion.attention import win_report as wr  # noqa: E402
from orion.attention import world_first as wf  # noqa: E402
from orion.prime.reads import expected_reads, known_changes, open_test_id  # noqa: E402
from orion.evals.leased_llm import OPERATOR_LANES, LaneRecalled, operator_lane  # noqa: E402
from orion.substrate.prediction_error_freshness import node_signal_label  # noqa: E402

SETTLE = timedelta(hours=1)          # after the last window closes: late ledger writes
VERB = "attention_win_match"
GRADER_MODEL = "27B"                 # the design fixes the local 27B
GRADER_LANE = "agent-gpu2"           # the seat the 27B runs on. Without a hold most agent calls go to another model
HOLDER = "operator:attention-win-report"
ASK_TIMEOUT_SEC = 180.0
FINISH_SEC = 600.0                   # most this run uses of the pool's grace: it can be an hour, and other work waits
FINISH_CLOCK = time.monotonic
LAST_CALL_SEC = 60.0                 # a recalled seat takes no new question with less than this left
GIVE_BACK_SEC = 10.0                 # and the last question ends this long before the pool's deadline
TRIES = 8                            # failed calls, or answers from another model
NOT_A_NUMBER_TRIES = 3
RETRY_SEC = 15.0
TIMES = frozenset({"at", "won_at", "offered_at", "thought_at", "opens", "closes", "started_at", "ended_at", "last_win", "first_at"})
STATIC_LABELS = (wf.CHAT_TALKING_LABEL, wf.CHAT_QUIET_LABEL, wf.HUB_BROWSING_LABEL, wf.HUB_NOT_BROWSING_LABEL)

# The only question asked of the offer table while the test runs. It names no arm.
TOTALS_SQL = """
SELECT count(*) AS wins, count(*) FILTER (WHERE counted) AS counted, max(won_at) AS last_win FROM attention_win_offer
 WHERE test_id = %(test_id)s
"""
COUNTED_AT_SQL = "SELECT won_at FROM attention_win_offer WHERE test_id = %(test_id)s AND counted ORDER BY won_at"  # no arm
WINS_SQL = """
SELECT win_id, source, loop_id, won_at, what_happened, salience, counted, why_not, arm, proof, offered_at, market_outcome,
       market_reason, question2_choices FROM attention_win_offer WHERE test_id = %(test_id)s ORDER BY won_at
"""
ACTS_SQL = """
SELECT act_id, parent_act_id, verb, object_ref, opened_at AS at FROM grammar_acts
 WHERE actor = 'prime' AND verb IN ('make', 'ask') AND opened_at > %(since)s AND opened_at <= %(until)s ORDER BY opened_at
"""
THOUGHTS_SQL = """
SELECT act_id, split_part(object_ref, ':', 2) AS thought_id, opened_at AS at, outcome_note AS note FROM grammar_acts
 WHERE actor = 'prime' AND object_ref LIKE 'prime_thought:%%' AND opened_at > %(since)s AND opened_at <= %(until)s
 ORDER BY opened_at
"""
WOKE_SQL = """
SELECT thought_id, thought_at, woke_ref, event_refs, line_loop_id, line_label, line_absent, did_something FROM prime_thought_attention
 WHERE thought_at > %(since)s AND thought_at <= %(until)s ORDER BY thought_at
"""
# A tool's arguments are stored as "<max-depth>", so this finds a read only when its "FROM <table>" is in the step's first
# words or comes back in its result. A name alone is not a read: most steps that name these tables are code reviews.
LOOKED_SQL = """
SELECT recorded_at AS at FROM orion_turn_step WHERE recorded_at > %(since)s AND recorded_at <= %(until)s
   AND (summary ~* %(names)s OR step::text ~* %(names)s) ORDER BY recorded_at
"""
TEST_TABLES = r"(from|join)\s+(\w+\.)?(substrate_attention_broadcast_log|want_ledger|attention_win_offer)"
OTHER_WANTS_SQL = """
SELECT DISTINCT ON (want_id) family, decided_at AS opens, (decision#>>'{want,window,latest}')::timestamptz AS closes FROM want_ledger
 WHERE family IN ('hub.world_pulse_read', 'vision.ask') AND outcome = 'funded'
   AND decided_at > %(since)s - interval '7 days' AND decided_at <= %(until)s ORDER BY want_id, decided_at
"""
FOCUS_SQL = """
SELECT focus_id::text AS focus_id, question, why FROM curiosity_focus_request
 WHERE chat_correlation_id LIKE 'prime:%%' AND created_at > %(since)s AND created_at <= %(until)s
"""
STORE_SQL = """
UPDATE attention_win_offer SET question2_choices = %(choices)s::jsonb
 WHERE win_id = %(win_id)s AND counted AND question2_choices IS NULL
"""
MODELS_SQL = """
SELECT model, count(*) AS n, min(recorded_at) AS opens, max(recorded_at) AS closes FROM llm_call_usage
 WHERE route IN ('prime', 'prime_starved') AND outcome = 'served' AND recorded_at > %(since)s AND recorded_at <= %(until)s
 GROUP BY model ORDER BY count(*) DESC
"""
# Only calls: a Prime call that got no answer leaves no thought.
CALLS_SQL = """
SELECT recorded_at AS at, outcome = 'served' AS answered FROM llm_call_usage
 WHERE route IN ('prime', 'prime_starved') AND recorded_at > %(since)s AND recorded_at <= %(until)s ORDER BY recorded_at
"""
FACT_SQLS = {"acts": ACTS_SQL, "thoughts": THOUGHTS_SQL, "woke": WOKE_SQL, "looked": LOOKED_SQL, "other_wants": OTHER_WANTS_SQL,
             "focus": FOCUS_SQL, "models": MODELS_SQL, "calls": CALLS_SQL}

Rows = Callable[..., Awaitable[list[dict[str, Any]]]]


class PsqlDb:
    """Reads in a READ ONLY transaction, through psql in the database container. ``write`` is used by --final only."""

    def _run(self, text: str) -> str:
        out = subprocess.run(["docker", "exec", "-i", "-u", "postgres", "orion-athena-sql-db", "psql", "-d", "conjourney", "-qAt",
                              "-v", "ON_ERROR_STOP=1"], input=text, capture_output=True, text=True)
        if out.returncode:
            raise RuntimeError(f"psql failed: {out.stderr.strip()[:400]}")
        return out.stdout

    async def rows(self, sql: str, **p: Any) -> list[dict[str, Any]]:
        body = (sql % {k: literal(v) for k, v in p.items()}).strip()
        got = json.loads(self._run(f"BEGIN READ ONLY; SELECT coalesce(json_agg(q), '[]') FROM ({body}) q; COMMIT;"))
        return [{k: datetime.fromisoformat(v) if k in TIMES and isinstance(v, str) else v for k, v in r.items()} for r in got]

    async def write(self, sql: str, **p: Any) -> None:
        self._run(sql % {k: literal(v) for k, v in p.items()})


async def standing(rows: Rows, test_id: str, now: datetime) -> dict[str, Any]:
    """Where the test stands, without an arm."""
    started = (await rows(PROVEN_SQL, test_id=test_id, prefix=wo.REF_PREFIX, soon=f"{wo.PROOF_WAKE.total_seconds():.0f} seconds"))[0]["at"]
    totals = (await rows(TOTALS_SQL, test_id=test_id))[0]
    gaps = [(g["started_at"], g["ended_at"]) for g in await rows(GAP_ROWS_SQL)]
    last_row = (await rows(LAST_ROW_SQL))[0]["at"]
    if last_row is not None:
        gaps.append((last_row, now))
    reads = await rows(READS_SQL, since=started) if started is not None else []
    changed_at = reads[0]["at"] if reads else None
    state = "proving" if started is None else wo.trial_state(
        started_at=started, now=now, counted_at=[r["won_at"] for r in await rows(COUNTED_AT_SQL, test_id=test_id)],
        gaps=gaps, changed_at=changed_at)
    over = state in ("over", "changed")
    if state == "over" and changed_at is not None and (totals["last_win"] is None or totals["last_win"] + wr.WINDOW <= changed_at):
        changed_at = None  # it changed after the test had ended, so no win of the test saw it
    settled = totals["last_win"] is None or now >= totals["last_win"] + wr.WINDOW + SETTLE
    return {"started_at": started, "wins": totals["wins"], "counted": totals["counted"], "last_win": totals["last_win"],
            "over": over, "settled": settled, "state": state, "changed_at": changed_at,
            "reads_before": reads[0]["before"] if reads else None, "reads_after": reads[0]["after"] if reads else None,
            "reads_from": reads[0]["first_at"] if reads else None, "unrecorded": reads[0]["unrecorded"] if reads else None}


def _span(st: dict[str, Any], now: datetime) -> dict[str, datetime]:
    """What the facts are read over: from a day before the start, so the first win's earlier steps are in."""
    end = min(now, st["last_win"] + wr.WINDOW) if st["last_win"] else now
    if st["changed_at"] is not None:
        end = min(end, st["changed_at"])
    return {"since": st["started_at"] - wo.DAY, "until": end}


async def dry_run(rows: Rows, test_id: str, now: datetime) -> list[str]:
    st = await standing(rows, test_id, now)
    if st["started_at"] is None:
        return ["the clock has not started"]
    out = [f"clock started {st['started_at']:%Y-%m-%d %H:%MZ}; wins seen {st['wins']}; counted {st['counted']} of "
           f"{wo.TARGET_COUNTED}; over: {st['over']}",
           "what Prime reads: " + ("not recorded, so a change would not be seen" if st["reads_before"] is None
                                   else "the same since the start" if st["changed_at"] is None
                                   else f"changed {st['changed_at']:%Y-%m-%d %H:%MZ}" + (", which ended the test" if st["state"] == "changed" else ""))
           + (f"; not recorded for {st['unrecorded']} thoughts (first recorded one: {st['reads_from']:%Y-%m-%d %H:%MZ})"
              if st["unrecorded"] else "")]
    out += [f"KNOWN CHANGE, so this test does not measure one Prime: {c}" for c in known_changes(test_id)]

    async def total(sql: str, **p: Any) -> int:
        return (await rows(f"SELECT count(*) AS n FROM ({sql.strip()}) counted_only", **p))[0]["n"]

    out.append(f"query wins: {await total(WINS_SQL, test_id=test_id)} rows")  # proves the columns exist; only the count comes back
    span = {"since": st["started_at"] - wo.DAY, "until": now}
    for name, sql in FACT_SQLS.items():
        extra = {"names": TEST_TABLES} if name == "looked" else {}
        out.append(f"query {name}: {await total(sql, **span, **extra)} rows")
    return out


async def guard_check(rows: Rows, test_id: str) -> str:
    """Would the guard fire? Runs the reader's own query over the live thoughts, then again with one made-up later thought added
    inside the query. Reads only, stores nothing, and touches no win, so it is safe while the test runs."""
    started = (await rows(PROVEN_SQL, test_id=test_id, prefix=wo.REF_PREFIX, soon=f"{wo.PROOF_WAKE.total_seconds():.0f} seconds"))[0]["at"]
    if started is None:
        return "the clock has not started"
    made_up = READS_SQL.replace("FROM prime_thought_attention WHERE", "FROM (SELECT thought_at, prime_reads FROM prime_thought_attention "
                                "UNION ALL SELECT now() + interval '1 second', ARRAY['MADE UP']) thoughts WHERE", 1)
    if made_up == READS_SQL:
        raise RuntimeError("the reader's query changed shape, so this check tests nothing: update guard_check")
    real, fake = await rows(READS_SQL, since=started), await rows(made_up, since=started)
    if not real:
        return "no thought since the start recorded what it could read: the guard has nothing to compare with yet"
    if real[0]["at"] is not None:
        return f"the guard has fired: what Prime reads changed at {real[0]['at']:%Y-%m-%d %H:%MZ}"
    fires = fake[0]["at"] is not None and fake[0]["after"] == ["MADE UP"]
    file, live = set(expected_reads()), set(real[0]["before"])
    same = "the live list is the one in the file" if file == live else (
        f"THE LIVE LIST IS NOT THE ONE IN THE FILE, so the pull request check can not be trusted: only live {sorted(live - file)}, "
        f"only in the file {sorted(file - live)}")
    return f"{same}. Live thoughts: no change. With one made-up change added: {'the guard fires' if fires else 'THE GUARD DOES NOT FIRE'}"


async def load_facts(rows: Rows, test_id: str, st: dict[str, Any], now: datetime) -> wr.Facts:
    span = _span(st, now)
    got = {name: await rows(sql, **span, **({"names": TEST_TABLES} if name == "looked" else {})) for name, sql in FACT_SQLS.items()}
    for name in ("models", "calls"):  # these two are told as the test's own, so not from the day before it
        got[name] = await rows(FACT_SQLS[name], since=st["started_at"], until=span["until"])
    wins = [w if not w["counted"] or wo.read_by_one_prime(w["won_at"], st["changed_at"])
            else {**w, "counted": False, "why_not": "prime_changed"} for w in await rows(WINS_SQL, test_id=test_id)]
    return wr.Facts(test_id=test_id, started_at=st["started_at"], ended_at=span["until"], wins=wins,
                    changed_at=st["changed_at"], reads_before=st["reads_before"], reads_after=st["reads_after"],
                    reads_from=st["reads_from"], unrecorded=st["unrecorded"] or 0,
                    known_changes=known_changes(test_id), models=got["models"], calls=got["calls"],
                    acts=got["acts"], thoughts=got["thoughts"], woke=got["woke"], looked=[r["at"] for r in got["looked"]],
                    other_wants=got["other_wants"], focus={r["focus_id"]: r for r in got["focus"]})


def _as_json(v: Any) -> Any:
    return json.loads(v) if isinstance(v, str) else v


async def stored_choices(rows: Rows, write: Callable[..., Awaitable[None]], facts: wr.Facts) -> dict[str, Any]:
    """win_id -> its four descriptions. Drawn and stored once; what is stored is what is used."""
    for w in wr.counted(facts):
        if w["question2_choices"] is None and wr.moves_after(w, facts):
            drawn = wr.draw_choices(w, facts.wins)
            if drawn:
                await write(STORE_SQL, win_id=w["win_id"], choices=json.dumps(drawn, ensure_ascii=False))
    return {w["win_id"]: _as_json(w["question2_choices"]) for w in await rows(WINS_SQL, test_id=facts.test_id)
            if w["question2_choices"] is not None}


# --- the grader ------------------------------------------------------------------------------

Ask = Callable[[str], Awaitable[tuple[str, str]]]   # prompt -> (reply, the model that answered)
PREFLIGHT = wr.grader_prompt("Why did the office get so warm this afternoon?", [
    "A car stopped in the street.", "Juniper opened a page about music.", "The office was 4 degrees warmer than forecast.",
    "The walkway camera saw a cat."])
PREFLIGHT_ANSWER = 2
REHEARSAL_EVENTS = ("The office ran two degrees warmer than forecast.", "A red chair came into view of the camera.",
                    "Juniper opened a page about music.", "A white car stopped in the street.")
REHEARSAL_MOVES = ("Why is the room heating up today?", "Where did that new piece of furniture come from?",
                   "What has Juniper been listening to?", "Who parked outside just now?")


async def ask_one(ask: Ask, prompt: str, model_part: str) -> tuple[Optional[int], str]:
    """(pick, model). Asks again when the call failed, another model answered, or the reply is not a number. None: three
    replies from the right model held no number. A failed call is never an answer."""
    failed: list[str] = []
    no_number = 0
    while len(failed) < TRIES:
        try:
            reply, answered_by = await ask(prompt)
        except LaneRecalled:
            raise  # the seat is gone: run again later, the answers so far are kept
        except Exception as exc:  # noqa: BLE001 -- a timeout or a refusal: tried again, and named if it never works
            failed.append(f"{type(exc).__name__}: {exc}"[:200])
            await asyncio.sleep(RETRY_SEC)
            continue
        if model_part.lower() not in answered_by.lower():
            failed.append(f"answered by {answered_by or 'an unnamed model'}")
            await asyncio.sleep(RETRY_SEC)
            continue
        pick = wr.parse_answer(reply)
        if pick is not None:
            return pick, answered_by
        no_number += 1
        if no_number >= NOT_A_NUMBER_TRIES:
            return None, answered_by
    raise RuntimeError(f"no usable answer from a model named like {model_part!r} in {TRIES} tries ({'; '.join(sorted(set(failed)))}). "
                       "Nothing was decided. Run again later; the answers so far are kept.")


def read_book(kept: Path) -> dict[str, Any]:
    """The grading record: which model, each prompt as sent with its answer, and each run's seat, calls and failed calls."""
    book = json.loads(kept.read_text()) if kept.exists() else {}
    return {"model": "", "answers": {}, "runs": [], **book}


def prompts_of(items: Iterable[wr.Item]) -> list[str]:
    return sorted({p for i in items for p in (i.prompt, i.prompt_no_echo) if p})


def _key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


async def grade(ask: Ask, items: Iterable[wr.Item], kept: Path, model_part: str,
                seat: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """Every prompt graded by one model. The record is written after each answer, and when the run stops for any reason."""
    book = read_book(kept)
    this = {"began_at": datetime.now(timezone.utc).isoformat(), "seat": seat or {}, "calls": 0, "failed": 0}
    began = time.monotonic()

    async def counted_ask(prompt: str) -> tuple[str, str]:
        this["calls"] += 1
        try:
            return await ask(prompt)
        except LaneRecalled:
            this["calls"] -= 1  # the seat was gone before the question was sent
            raise
        except Exception:
            this["failed"] += 1
            raise

    def keep() -> None:
        kept.write_text(json.dumps({**book, "runs": [*book["runs"], {**this, "held_sec": round(time.monotonic() - began, 1)}]}, indent=1))

    try:
        pick, model = await ask_one(counted_ask, PREFLIGHT, model_part)
        this["easy_question"] = {"prompt": PREFLIGHT, "right": PREFLIGHT_ANSWER, "pick": pick, "model": model}
        if pick != PREFLIGHT_ANSWER:
            raise RuntimeError(f"the grader failed an easy question (answered {pick}); nothing was graded")
        if book["model"] not in ("", model):
            raise RuntimeError(f"{kept} was graded by {book['model']} and {model} answers now. One model must grade the whole set: "
                               "move that file away and run again.")
        book["model"] = model
        for prompt in prompts_of(items):
            if _key(prompt) not in book["answers"]:
                pick, _ = await ask_one(counted_ask, prompt, model)
                book["answers"][_key(prompt)] = {"prompt": prompt, "pick": pick, "at": datetime.now(timezone.utc).isoformat()}
                keep()
    finally:
        keep()
    return read_book(kept)


async def rehearse(asker: Callable[[], AsyncContextManager[tuple[Ask, Mapping[str, Any]]]], out: Path, model_part: str) -> str:
    """The whole grading path on made-up moves with known answers. Reads no table, so it is safe while the test runs."""
    items = [wr.Item(f"made-up-{i}", wr.OFFERED, i % 4, p, p) for i, p in enumerate(wr.grader_prompt(t, REHEARSAL_EVENTS) for t in REHEARSAL_MOVES)]
    out.mkdir(parents=True, exist_ok=True)
    async with asker() as (ask, seat):
        async def shown(prompt: str) -> tuple[str, str]:
            reply, model = await ask(prompt)
            print(f"raw reply {reply!r} from {model}")
            return reply, model
        book = await grade(shown, items, out / "rehearsal.json", model_part, seat)
    right = sum(book["answers"][_key(i.prompt)]["pick"] == i.answer for i in items)
    return f"{right} of {len(items)} made-up moves matched. Grader: {grading_words(book, prompts_of(items), 'rehearsal.json')}."


def grading_words(book: Mapping[str, Any], prompts: Iterable[str], kept: str = "grades.json") -> str:
    """How the grading went, for the report."""
    silent = sum(1 for p in prompts if book["answers"][_key(p)]["pick"] is None)
    runs = book["runs"]
    leases = ", ".join(f"{r['seat']['lease_id']} on {r['seat'].get('role')}" for r in runs if r["seat"].get("lease_id")) or "none recorded"
    recalls = [r["seat"]["recall"] for r in runs if r["seat"].get("recall")]
    return (f"{book['model']}. It got the easy question right first. {sum(r['calls'] for r in runs)} calls, "
            f"{sum(r['failed'] for r in runs)} failed and tried again; {silent} prompts got no number, counted as wrong. It held a GPU seat "
            f"for {sum(r['held_sec'] for r in runs):.0f} s (gpu_pool_events lease: {leases}). The pool asked for the seat back in "
            f"{len(recalls)} runs; {sum(r['calls_after'] for r in recalls)} calls were made after that, and "
            f"{sum(r['seat'].get('answers_after_end', 0) for r in runs)} answers came after the seat's time had ended. Every prompt and answer is in {kept}")


def cortex_request(prompt: str, trace_id: str, hold: Mapping[str, Any], read_timeout_sec: float = ASK_TIMEOUT_SEC) -> Any:
    """One call under the run's GPU hold. The worker lane is background, so it never sits in front of a reply to Juniper."""
    from orion.core.bus.bus_schemas import LLMMessage
    from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, RecallDirective

    return CortexClientRequest(
        mode="brain", route_intent="none", verb=VERB, packs=[],
        options={"llm_route": "agent", "llm_lane": "agent", "execution_lane": "background", "gpu_lease": dict(hold),
                 "caller_messages_verbatim": True, "skip_brain_reply_context": True, "skip_unified_beliefs": True,
                 "skip_autonomy_context": True, "skip_chat_stance_inputs": True, "no_write": True, "skip_spark_candidate_publish": True,
                 "temperature": 0.0, "max_tokens": 16, "purpose": "classify",
                 "chat_template_kwargs": {"enable_thinking": False}, "gateway_read_timeout_sec": read_timeout_sec},
        recall=RecallDirective(enabled=False),
        context=CortexClientContext(messages=[LLMMessage(role="system", content=wr.GRADER_SYSTEM),
                                              LLMMessage(role="user", content=prompt)],
                                    trace_id=trace_id, metadata={"purpose": "classify"}))


def read_reply(body: dict[str, Any]) -> tuple[str, str]:
    """(the answer, the model that gave it) from a cortex result. Raises when the call failed."""
    from orion.cognition.cortex_payload_extract import cortex_exec_failure_detail, gateway_chat_fields_from_cortex_payload

    fields = gateway_chat_fields_from_cortex_payload(body)
    model = str(fields["raw"].get("model") or "")
    for step in body.get("steps") or []:
        block = ((step or {}).get("result") or {}).get("LLMGatewayService") if isinstance(step, dict) else None
        if isinstance(block, dict) and block.get("model_used"):
            model = str(block["model_used"])
    if body.get("ok") is False or (not fields["content"] and not model):
        raise RuntimeError(f"cortex call failed: {cortex_exec_failure_detail(body) or 'no text'}")
    return fields["content"], model


@contextlib.asynccontextmanager
async def cortex_asker(bus: Any, lane_name: str = GRADER_LANE) -> AsyncIterator[tuple[Ask, dict[str, Any]]]:
    """Waits for the grader's seat, holds it for the block, and asks through cortex under that hold. No seat: LaneUnavailable,
    so no report is written and nothing is decided."""
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    stop_at: Optional[float] = None

    async def ask(prompt: str) -> tuple[str, str]:
        nonlocal stop_at
        if stop_at is None and lane.lease.recalled.is_set():
            stop_at = FINISH_CLOCK() + FINISH_SEC
            seat["recall"] = {"seen_at": datetime.now(timezone.utc).isoformat(), "calls_after": 0,
                              "recall_by": lane.lease.recall_by.isoformat() if lane.lease.recall_by else None}
        left = min(lane.grace_left_sec(), float("inf") if stop_at is None else stop_at - FINISH_CLOCK())
        lane.check(min_grace_sec=LAST_CALL_SEC if left >= LAST_CALL_SEC else None)  # recalled: grade on for a while, then stop
        wait = min(ASK_TIMEOUT_SEC + 10, left - GIVE_BACK_SEC)
        if "recall" in seat:
            seat["recall"]["calls_after"] += 1
        corr = str(uuid4())
        reply_to = f"orion:cortex:result:{corr}"
        req = cortex_request(prompt, corr, lane.ref().model_dump(mode="json"), wait - 10)
        env = BaseEnvelope(kind="cortex.orch.request", source=ServiceRef(name="attention-win-report", version="1", node="athena"),
                           correlation_id=corr, reply_to=reply_to, payload=req.model_dump(mode="json"))
        msg = await bus.rpc_request("orion:cortex:request", env, reply_channel=reply_to, timeout_sec=wait)
        decoded = bus.codec.decode(msg.get("data"))
        if not decoded.ok:
            raise RuntimeError(f"cortex reply unreadable: {decoded.error}")
        body = decoded.envelope.payload
        answer = read_reply(body if isinstance(body, dict) else body.model_dump(mode="json"))
        if lane.grace_left_sec() <= 0:  # the hold ended while the question was out. The model still answered: it counts, and is named
            seat["answers_after_end"] = seat.get("answers_after_end", 0) + 1
        return answer

    async with operator_lane(lane_name, holder=HOLDER, bus=bus) as lane:
        seat = {k: lane.summary()[k] for k in ("lease_id", "holder", "work_class", "role")}  # gains "recall" and "answers_after_end" when they happen
        yield ask, seat


def source_labels(sources: Iterable[str]) -> set[str]:
    """What a source is called where Orion reads it, so a move that quotes the name does not give the win away."""
    out = set(STATIC_LABELS)
    for s in sources:
        out.add(node_signal_label(s))
        name = " ".join(s.partition(":")[2].replace(".", " ").replace("_", " ").split())
        for n in {name, name.removeprefix("substrate "), name.removeprefix("prediction ")}:
            out.add(node_signal_label(s, n))
    return out


async def final(rows: Rows, write: Callable[..., Awaitable[None]], asker: Callable[[], AsyncContextManager[tuple[Ask, Mapping[str, Any]]]], *,
                test_id: str, now: datetime, out: Path, model_part: str = GRADER_MODEL) -> str:
    """The report. Refuses, before any arm is read, unless the test is over and its last window has closed."""
    st = await standing(rows, test_id, now)
    if not st["over"] or not st["settled"]:
        raise SystemExit(f"REFUSED: the test still runs ({st['counted']} of {wo.TARGET_COUNTED} counted wins, last window closed: "
                         f"{st['settled']}). Nobody looks at the result before it ends. Use --dry-run.")
    facts = await load_facts(rows, test_id, st, now)
    choices = await stored_choices(rows, write, facts)
    labels = source_labels(w["source"] for w in facts.wins) | {str(t["line_label"]) for t in facts.woke if t["line_label"]}
    items, skipped = wr.grading_items(facts, choices, labels)
    out.mkdir(parents=True, exist_ok=True)
    prompts, answers, words = prompts_of(items), {}, "none: no move could be graded"
    if prompts:
        book = read_book(out / "grades.json")
        if any(_key(p) not in book["answers"] for p in prompts):  # all graded already: no seat is needed
            async with asker() as (ask, seat):
                book = await grade(ask, items, out / "grades.json", model_part, seat)
        answers, words = {p: book["answers"][_key(p)]["pick"] for p in prompts}, grading_words(book, prompts)
    report = wr.render(wr.build(facts, wr.score(items, answers), grader=words, skipped=skipped))
    (out / "report.md").write_text(report)
    return report


async def main(a: argparse.Namespace) -> int:
    db, now = PsqlDb(), datetime.now(timezone.utc)
    if a.dry_run:
        print("\n".join(await dry_run(db.rows, a.test_id, now)))
        return 0
    if a.guard_check:
        print(await guard_check(db.rows, a.test_id))
        return 0
    if a.out is None:
        raise SystemExit("--final and --rehearse need --out")
    url = os.environ.get("ORION_BUS_URL")
    if not url:
        raise SystemExit("--final and --rehearse need ORION_BUS_URL")
    from orion.core.bus.async_service import OrionBusAsync

    bus = OrionBusAsync(url=url)
    await bus.connect()
    try:
        if a.rehearse:
            print(await rehearse(lambda: cortex_asker(bus, a.grader_lane), a.out, a.grader_model))
            return 0
        print(await final(db.rows, db.write, lambda: cortex_asker(bus, a.grader_lane), test_id=a.test_id, now=now, out=a.out, model_part=a.grader_model))
    finally:
        await bus.close()
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--guard-check", action="store_true", help="would the test stop if Prime changed? Reads only; safe while it runs")
    mode.add_argument("--rehearse", action="store_true", help="grade made-up moves on the real path; safe while the test runs")
    mode.add_argument("--final", action="store_true")
    p.add_argument("--test-id", default=open_test_id())
    p.add_argument("--out", type=Path)
    p.add_argument("--grader-model", default=GRADER_MODEL, help="part of the model's name; the report prints the full name")
    p.add_argument("--grader-lane", default=GRADER_LANE, choices=sorted(OPERATOR_LANES), help="the GPU seat that runs that model")
    raise SystemExit(asyncio.run(main(p.parse_args())))
