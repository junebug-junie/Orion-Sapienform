#!/usr/bin/env python3
"""Replay the Understanding prompt on stored chat turns, before any workflow is built on it. Writes nothing to a database.

Step 1a.0 of docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md (acceptance check 1). Two parts:

1. **Kinds.** The words of the newest readable live row of every allowed event kind, and how many of its last ``--rows-per-kind``
   rows are readable. Several rows, because one reading without a journal entry says nothing about the kind. Exit 1 when a
   kind declared readable has no readable row, or no row at all.
2. **Replay** (``--turns N``). Juniper's last N stored turns, oldest first, as one chain: each run sees what a live run would
   have seen when the turn's event was stored (``ingested_at``, about 6 minutes after the turn), and the picture the run
   before it left. Reports seat time, stored, refused and restated claims, and wording-only runs. Exit 1 when a call
   brought no reply back, or when no run was answered at all.

    .venv/bin/python scripts/analysis/benchmark_understanding_prompt.py                     # kinds only, no model call
    .venv/bin/python scripts/analysis/benchmark_understanding_prompt.py --turns 40 --out ~/.orion/understanding/bench.json
    .venv/bin/python scripts/analysis/benchmark_understanding_prompt.py --turns 40 --no-model --show-text

The connection cannot write: it is opened with ``default_transaction_read_only=on``, and the script stops unless Postgres
confirms that. The login it uses is the durable-runs service's own, which could write otherwise.

Limits of the replay, printed with the result:

* Prime's concerns come from the saved state: the ones held now, plus the closed ones still in its record. A run from before the
  record's oldest close may lack some, and is counted under ``concerns_not_fully_known``. A closed one has no event link, so it
  takes no reserved seat.
* A memory invalidated since the turn reads as unreadable, though a live run could have cited it.
* Seat time is the pool's own ``held_ms`` for the call, however the seat ended (released, expired or aborted), each seat
  counted once. A call with no such record is counted as unmeasured, never estimated.
* An older event the picture rests on is shown with the words it has today, as a live run would show it.

``--out`` is written owner-only (mode 600): it holds private text. It is written even when the chain stops half way.
Event and claim text stays off stdout unless ``--show-text`` is given.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
for _path in (REPO, REPO / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from orion.integration.organs import load_organs  # noqa: E402
from orion.understanding.evidence import ALLOWED_KINDS, EVIDENCE_RULES, evidence_text  # noqa: E402
from orion.understanding.gather import gather  # noqa: E402
from orion.understanding.prompt import (  # noqa: E402
    PICTURE_AIM, Concern, ParsedReply, PromptInputs, UnderstandingReplyError, build_prompt, parse_reply,
)
from orion.understanding.sql import (  # noqa: E402
    ARC_SUBJECTS_SQL, BODY_SQL, EVENTS_BY_ID_SQL, WINDOW_EVENTS_SQL, bodies_by_event, body_params,
)
from orion.understanding.verify import MERGED, NOT_RETURNED, Verified, as_candidate, standing_text, verify  # noqa: E402

CALLER = "understanding-bench"  # gpu_pool_events records it as holder http:openai/understanding-bench
FIRST_WINDOW = timedelta(hours=24)  # what a run with no earlier version looks back on
PRIME_STATE_KEY = "orion:prime:state"

NEWEST_ROWS_SQL = """
SELECT e.* FROM unnest(%(kinds)s::text[]) AS k(kind)
CROSS JOIN LATERAL (
  SELECT event_id, source_kind, occurred_at, label, verdict, payload_json, source_ref, correlation_id
  FROM temporal_self_event WHERE source_kind = k.kind ORDER BY occurred_at DESC LIMIT %(n)s) e
"""
# Juniper's own turns. Orion's messages to her are chat_turn events too, with another speaker and a blank prompt.
TURNS_SQL = """
SELECT e.event_id, e.ingested_at FROM temporal_self_event e JOIN chat_history_log h ON h.id = e.source_ref
WHERE e.source_kind = 'chat_turn' AND e.payload_json->>'speaker' = 'juniper' AND btrim(coalesce(h.prompt, '')) <> ''
ORDER BY e.ingested_at DESC LIMIT %(n)s
"""
# A seat ends in one of three ways, and each end row carries held_ms. A seat that expired or was aborted and was not
# granted again gets a 'released' row right after, with (nearly) the same held_ms: 159 leases in the 7 days to
# 2026-12-22 read granted > expired > released. So per lease, only the first end row after each grant counts
# (seats_by_call). One that was granted again reads granted > aborted > granted > released: two seats, both counted.
SEAT_ENDS = ("released", "expired", "aborted")
SEAT_SQL = """
SELECT turn_correlation_id AS corr, lease_id, created_at, event, role, waited_ms, held_ms FROM gpu_pool_events
WHERE turn_correlation_id = ANY(%(corrs)s) AND event IN ('granted', 'released', 'expired', 'aborted')
"""
# Claims are asked for in Orion's first person. "they" or "it" for Orion cannot be told from other uses, so only the name
# counts; a claim that quotes someone who says "Orion" counts too.
THIRD_PERSON = re.compile(r"\bOrion\b(?!-)")
READ_ONLY = "-c default_transaction_read_only=on"
# call_failed: no reply came back. model_error: a reply came back and cannot be used. not_asked: --no-model.
UNANSWERED = ("call_failed", "model_error", "not_asked")


# ----------------------------------------------------------------------------------------------- pure

def kind_report(rows: Sequence[Mapping[str, Any]], bodies: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One entry per allowed kind. ``rows``: its newest rows. ``ok`` False: declared readable, and no row proves it."""
    by_kind: dict[str, list[Mapping[str, Any]]] = {k: [] for k in ALLOWED_KINDS}
    for row in rows:
        by_kind[str(row["source_kind"])].append(row)
    out = []
    for kind in sorted(by_kind):
        newest = sorted(by_kind[kind], key=lambda r: r["occurred_at"], reverse=True)
        seen = [(r, evidence_text(r, bodies.get(str(r["event_id"])))) for r in newest]
        readable = [(r, e) for r, e in seen if e.readable]
        shown = (readable or seen or [(None, None)])[0]
        source = EVIDENCE_RULES[kind].source
        out.append({
            "kind": kind, "source": source, "rows": len(seen), "readable": len(readable),
            "unreadable_reasons": dict(Counter(e.reason for _, e in seen if not e.readable)),
            "occurred_at": shown[0]["occurred_at"].isoformat() if shown[0] else None,
            "text": shown[1].text if shown[1] else None,
            "ok": source == "none" or bool(readable)})
    return out


def concerns_at(state: Mapping[str, Any], as_of: datetime) -> tuple[list[Concern], list[str], bool]:
    """(the concerns Prime held at ``as_of``, their refs, whether that list is complete).

    The record keeps only the last closes, so before its oldest one "no concerns" would mean "not known"."""
    from orion.prime.state import PrimeStateV1
    from orion.prime.thought import held_now_refs

    full = PrimeStateV1.model_validate(state)
    current = [c for c in full.concerns if c.opened_at <= as_of]
    closed = {r.concern_id: r for r in full.concern_record if r.opened_at <= as_of < r.closed_at}
    for c in current:
        closed.pop(c.concern_id, None)
    held = held_now_refs(full.model_copy(update={"concerns": current}))
    return ([Concern(c.concern_id, c.text) for c in (*current, *closed.values())],
            [*held, *(f"prime_concern:{i}" for i in closed)],
            bool(full.concern_record) and as_of >= min(r.closed_at for r in full.concern_record))


@dataclass
class Run:
    trigger: str
    as_of: str
    # version | nothing_changed (the model said so, or everything it wrote was refused)
    # | wording_only (something it wrote passed, and code saw no change)
    # | no_valid_claims | model_error | call_failed | not_asked
    outcome: str
    correlation_id: str = ""
    prompt_chars: int = 0
    gathered_by_kind: dict[str, int] = field(default_factory=dict)
    concerns: int = 0
    concerns_known: bool = True
    previous: int = 0
    new_claims: int = 0  # claims the model wrote, not the ones it kept word for word
    refused_new: dict[str, int] = field(default_factory=dict)
    refused_citations_by_kind: dict[str, int] = field(default_factory=dict)
    refused_drops: dict[str, int] = field(default_factory=dict)
    concern_restatements: int = 0
    unread_names: int = 0  # entries of keep, replaces or dropped that name no claim the model was shown, and concerns after the first
    kept: int = 0  # claims in the version this run stored
    left: int = 0  # claims in the picture after the run, stored or not
    picture: list[dict[str, Any]] = field(default_factory=list)
    dropped: list[dict[str, Any]] = field(default_factory=list)
    model: Optional[str] = None
    latency_ms: Optional[int] = None  # the whole call, the wait for a seat included
    completion_tokens: Optional[int] = None
    error: Optional[str] = None
    prompt: str = ""
    reply: str = ""


def judge_reply(parsed: ParsedReply, **checks: Any) -> tuple[str, Verified, int, dict[str, int]]:
    """(outcome, what verify stored, claims the model wrote, why the refused ones of those were refused)."""
    verified = verify(parsed.candidates, model_drops=parsed.drops, **checks)
    if parsed.candidates is None:
        return verified.outcome, verified, 0, {}
    carried = {as_candidate(c) for c in checks["previous"]}
    fresh = sum(c not in carried for c in parsed.candidates)
    # A kept claim that lost its evidence is refused too, and is not counted against the model.
    refused = Counter(verified.refused_claims_by_reason)
    refused.subtract(verified.refused_carried_by_reason)
    refused_new = {reason: n for reason, n in refused.items() if n > 0}
    # Wording only: something the model wrote passed, and the picture is still the same. When every claim it wrote was
    # refused, the picture is the same too, but for another reason; those claims are counted under refused_new.
    wording = verified.outcome == "nothing_changed" and fresh > sum(refused_new.values())
    return ("wording_only" if wording else verified.outcome), verified, fresh, refused_new


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Nearest rank, so the figure is always a value that was measured."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)] if ordered else None


def seats_by_call(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """correlation id -> {waited_ms, held_ms, role, ended} from the pool's own events. A retried call adds its seats up.

    ``ended``: how each of the call's seats ended, one of SEAT_ENDS per seat. Per lease, in time order, only the first
    end row after a grant is a seat's end: the 'released' row that follows an 'expired' or 'aborted' one repeats it."""
    out: dict[str, dict[str, Any]] = {}
    by_lease: dict[tuple[str, Any], list[Mapping[str, Any]]] = {}
    for row in rows:
        out.setdefault(str(row["corr"]), {})
        if row["event"] == "granted" or row["event"] in SEAT_ENDS:
            by_lease.setdefault((str(row["corr"]), row.get("lease_id")), []).append(row)

    def in_time(row: Mapping[str, Any]) -> tuple[bool, Any, int]:
        at = row.get("created_at")  # at the same instant: the grant, then how it ended, then 'released'
        return at is None, at or 0, {"granted": 0, "released": 2}.get(row["event"], 1)

    for (corr, _), events in by_lease.items():
        seat, held = out[corr], True  # True at the start: an end row whose grant row is missing still counts once
        for row in sorted(events, key=in_time):
            if row["event"] == "granted":
                held, seat["role"] = True, row.get("role")
                if row.get("waited_ms") is not None:
                    seat["waited_ms"] = seat.get("waited_ms", 0.0) + float(row["waited_ms"])
            elif held:
                held = False
                seat.setdefault("ended", []).append(row["event"])
                if row.get("held_ms") is not None:
                    seat["held_ms"] = seat.get("held_ms", 0.0) + float(row["held_ms"])
    return out


def _rate(part: int, whole: int) -> dict[str, Any]:
    return {"count": part, "of": whole, "rate": round(part / whole, 3) if whole else None}


def unanswered(runs: Sequence[Run]) -> Optional[str]:
    """Why a replay that asked the model cannot be trusted as a result, or None."""
    failed = sum(r.outcome == "call_failed" for r in runs)
    if failed:
        return f"{failed} of {len(runs)} calls brought no reply back"
    return None if any(r.outcome not in UNANSWERED for r in runs) else "no run was answered"


def summarize(runs: Sequence[Run], seats: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """``stored_new_claims`` is the design's valid-claim rate: claims the model wrote that a new version stored. A claim
    that passed every check in a run that changed nothing was not stored, and is counted apart."""
    held = [seats[r.correlation_id]["held_ms"] for r in runs if "held_ms" in seats.get(r.correlation_id, {})]
    waited = [seats[r.correlation_id]["waited_ms"] for r in runs if "waited_ms" in seats.get(r.correlation_id, {})]
    refused: Counter[str] = Counter()
    for r in runs:
        refused.update(r.refused_new)
    new = sum(r.new_claims for r in runs)
    passed = {o: sum(r.new_claims - sum(r.refused_new.values()) for r in runs if r.outcome == o)
              for o in ("version", "wording_only")}
    answered = [r for r in runs if r.outcome not in UNANSWERED]
    with_picture = [r for r in answered if r.previous]
    stored = [r for r in runs if r.outcome == "version"]
    texts = {c["claim_text"] for r in stored for c in r.picture}  # a claim kept through five versions counts once
    silent = [sum(d["reason"] == NOT_RETURNED for d in r.dropped) / r.previous for r in stored if r.previous]
    # Every run that was answered: a miss can drop claims too. A merged claim lives on in another one. New claims do not
    # make up for lost ones, so a picture that keeps its size can still show a loss.
    lost = [sum(d.get("detail") != MERGED for d in r.dropped) / r.previous for r in with_picture]
    return {
        "runs": len(runs),
        "outcomes": dict(Counter(r.outcome for r in runs)),
        "concerns_not_fully_known": _rate(sum(not r.concerns_known for r in runs), len(runs)),
        "seat_ms": {"n": len(held), "unmeasured": len(runs) - len(held), "median": percentile(held, 0.5),
                    "p95": percentile(held, 0.95), "max": max(held, default=None)},
        "wait_ms": {"n": len(waited), "median": percentile(waited, 0.5), "p95": percentile(waited, 0.95)},
        "seat_ends": dict(Counter(end for r in runs for end in seats.get(r.correlation_id, {}).get("ended", ()))),
        "roles": dict(Counter(str(seats[r.correlation_id].get("role")) for r in runs if r.correlation_id in seats)),
        "models": dict(Counter(str(r.model) for r in runs)),
        "stored_new_claims": _rate(passed["version"], new),
        "passed_but_changed_nothing": _rate(passed["wording_only"], new),
        "restated": _rate(refused.get("restatement_only", 0), new),
        "restated_with_a_concern": _rate(sum(r.concern_restatements for r in runs), new),  # these pass
        "refused_by_reason": dict(refused),
        "dropped_by_reason": dict(Counter(str(d.get("reason")) for r in runs for d in r.dropped)),
        "refused_drops": dict(sum((Counter(r.refused_drops) for r in runs), Counter())),
        "unread_names": sum(r.unread_names for r in runs),
        # The share of the picture one stored version lost only because the model left the claims out.
        "not_returned_share": {"n": len(silent), "median": percentile(silent, 0.5), "max": max(silent, default=None)},
        # The share of the picture one run lost for any reason; dropped_by_reason says which. The alert is set from this.
        "picture_lost_share": {"n": len(lost), "median": percentile(lost, 0.5), "max": max(lost, default=None)},
        "wording_only": _rate(sum(r.outcome == "wording_only" for r in with_picture), len(with_picture)),
        "picture_size": {"median": percentile([r.kept for r in runs if r.outcome == "version"], 0.5),
                         "max": max((r.kept for r in runs if r.outcome == "version"), default=None)},
        # The prompt's own rules that code does not enforce: pictures over the aim, and different claims in the third person.
        # (Length is enforced: too_long.)
        "over_the_aim": _rate(sum(r.kept > PICTURE_AIM for r in stored), len(stored)),
        "third_person_claims": _rate(sum(bool(THIRD_PERSON.search(t)) for t in texts), len(texts)),
        "prompt_chars": {"median": percentile([r.prompt_chars for r in runs], 0.5),
                         "max": max((r.prompt_chars for r in runs), default=None)},
        "errors": [r.error for r in runs if r.error],
    }


# ----------------------------------------------------------------------------------------------- the reads and the chain

def read_bodies(conn: Any, events: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    found = {}
    for kind, (_, sql) in BODY_SQL.items():
        params = body_params(kind, events)
        found[kind] = conn.execute(sql, {k: v for k, v in params.items() if f"%({k})s" in sql}).fetchall()
    return bodies_by_event(events, found)


def read_standing(conn: Any, previous: Sequence[Any], as_of: datetime) -> dict[str, str]:
    """Today's words of the events the picture cites, read again by id (verify.standing_text)."""
    cited = sorted({cite.event_id for claim in previous for cite in claim.citations})
    if not cited:
        return {}
    rows = conn.execute(EVENTS_BY_ID_SQL, {"ids": cited}).fetchall()
    return standing_text(previous, events={str(r["event_id"]): r for r in rows}, bodies=read_bodies(conn, rows), as_of=as_of)


def replay(conn: Any, turns: Sequence[Mapping[str, Any]], state: Mapping[str, Any],
           ask: Optional[Callable[[str, str], dict[str, Any]]], say: Callable[[str], None],
           runs: Optional[list[Run]] = None) -> list[Run]:
    """``ask``: (prompt, correlation id) -> call_gateway's reply. None builds the prompts and asks nothing.

    ``runs``: the caller's list, filled as the chain goes, so a chain that stops half way still leaves its runs."""
    registry = load_organs()
    runs = [] if runs is None else runs
    previous: tuple = ()
    since: Optional[datetime] = None
    for turn in turns:
        as_of = turn["ingested_at"]
        start = since or as_of - FIRST_WINDOW
        concerns, held, known = concerns_at(state, as_of)
        arcs = [r[4:] for r in held if r.startswith("arc:")]
        subjects = {r["arc_id"]: r["subject_ref"] for r in conn.execute(ARC_SUBJECTS_SQL, {"ids": arcs}).fetchall()} if arcs else {}
        rows = conn.execute(WINDOW_EVENTS_SQL, {"since": start, "as_of": as_of, "kinds": sorted(ALLOWED_KINDS)}).fetchall()
        corr = f"understanding-bench-{uuid.uuid4()}"
        got = gather(rows, read_bodies(conn, rows), since=start, as_of=as_of, run_ref=corr, registry=registry, held=held,
                     arc_subjects=subjects)
        shown = build_prompt(got.events, as_of=as_of, concerns=concerns, previous=previous,
                             standing=read_standing(conn, previous, as_of))
        run = Run(trigger=str(turn["event_id"]), as_of=as_of.isoformat(), outcome="not_asked", correlation_id=corr,
                  prompt_chars=len(shown.prompt), gathered_by_kind=got.gathered_by_kind, concerns=len(concerns),
                  concerns_known=known, previous=len(previous), left=len(previous), prompt=shown.prompt)
        runs.append(run)
        if ask is not None:
            verified = _ask_and_verify(conn, run, shown, ask, version_id=corr, previous=previous, as_of=as_of,
                                       concern_ids={c.concern_id for c in concerns})
            if verified is not None and verified.outcome == "version":
                previous, since = verified.claims, as_of
            elif verified is not None and verified.dropped:
                # A miss stores no version and leaves its events for the next run, but the claims it dropped are gone.
                gone = {d.claim_id for d in verified.dropped}
                previous = tuple(c for c in previous if c.claim_id not in gone)
            run.left = len(previous)
        say(f"{run.as_of[:16]} {run.outcome}: {sum(got.gathered_by_kind.values())} events, "
            f"{len(concerns)}{'' if known else ' or more'} concerns, "
            f"{run.previous} claims before, {run.new_claims} written, {sum(run.refused_new.values())} refused, "
            f"{run.left} in the picture, {run.latency_ms} ms" + (f" | {run.error}" if run.error else ""))
    return runs


def _ask_and_verify(conn: Any, run: Run, shown: PromptInputs, ask: Callable[[str, str], dict[str, Any]],
                    **checks: Any) -> Optional[Verified]:
    try:
        reply = ask(shown.prompt, run.correlation_id)
    except Exception as exc:  # noqa: BLE001 -- a refused or failed call is a result here, counted as call_failed
        run.outcome, run.error = "call_failed", f"{type(exc).__name__}: {str(exc)[:200]}"
        return None
    run.reply, run.model, run.latency_ms = reply["text"], reply["model"], reply["latency_ms"]
    run.completion_tokens = (reply.get("usage") or {}).get("completion_tokens")
    if reply["finish_reason"] == "length":
        run.outcome, run.error = "model_error", "the reply was cut off at max_tokens"
        return None
    try:
        parsed = parse_reply(reply["text"], shown)
    except UnderstandingReplyError as exc:
        run.outcome, run.error = "model_error", str(exc)
        return None
    ids = {i for c in parsed.candidates or () for i in c.event_ids} | {
        cite.event_id for c in checks["previous"] for cite in c.citations}
    rows = conn.execute(EVENTS_BY_ID_SQL, {"ids": sorted(ids)}).fetchall()
    run.outcome, verified, run.new_claims, run.refused_new = judge_reply(
        parsed, events={str(r["event_id"]): r for r in rows}, bodies=read_bodies(conn, rows), **checks)
    run.refused_citations_by_kind = verified.refused_citations_by_kind
    run.refused_drops, run.unread_names = verified.refused_drops_by_reason, parsed.unread
    run.concern_restatements = verified.concern_restatements
    run.kept = len(verified.claims)
    run.picture = [c.model_dump(mode="json") for c in verified.claims]
    run.dropped = [d.model_dump(mode="json") for d in verified.dropped]
    return verified


def read_seats(conn: Any, runs: Sequence[Run], wait_sec: float = 45.0) -> dict[str, dict[str, Any]]:
    """The pool's events reach Postgres a little after the call ends, so ask again until every call that got a reply
    has the end of its seat."""
    corrs, deadline = [r.correlation_id for r in runs], time.monotonic() + wait_sec
    replied = [r.correlation_id for r in runs if r.latency_ms is not None]
    while True:
        seats = seats_by_call(conn.execute(SEAT_SQL, {"corrs": corrs}).fetchall())
        if all("ended" in seats.get(c, {}) for c in replied) or time.monotonic() >= deadline:
            return seats
        time.sleep(3.0)


def connect(dsn: str, opener: Optional[Callable[..., Any]] = None) -> Any:
    """A connection that cannot write, and that Postgres has confirmed cannot.

    Autocommit: a chain runs for many minutes, and one open transaction would hold back vacuum all that time. Under
    autocommit psycopg's ``conn.read_only`` does nothing, so the session itself is opened read-only."""
    kwargs: dict[str, Any] = {"autocommit": True, "options": READ_ONLY}
    if opener is None:
        import psycopg
        from psycopg.rows import dict_row

        opener, kwargs["row_factory"] = psycopg.connect, dict_row
    conn = opener(dsn, **kwargs)
    row = conn.execute("SHOW transaction_read_only").fetchone()
    if not row or row.get("transaction_read_only") != "on":
        conn.close()
        raise SystemExit("the connection is not read-only: nothing was read")
    return conn


def _live_tools() -> tuple[Callable[..., dict[str, Any]], Callable[[], str]]:
    from core_page_dry_run import call_gateway, default_dsn

    return call_gateway, default_dsn


def load_prime_state(url: str) -> dict[str, Any]:
    import redis

    raw = redis.Redis.from_url(url, decode_responses=True, socket_timeout=5).get(PRIME_STATE_KEY)
    if not raw:
        raise SystemExit(f"{PRIME_STATE_KEY} is empty: the replay would show no concerns and look the same as a quiet Prime")
    return json.loads(raw)


def write_private(path: str, content: str) -> None:
    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(content)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--turns", type=int, default=0, help="how many of Juniper's stored turns to replay (0: kinds only)")
    ap.add_argument("--no-model", action="store_true", help="with --turns: build the prompts, call nothing")
    ap.add_argument("--rows-per-kind", type=int, default=20)
    ap.add_argument("--route", default="metacog_background")
    ap.add_argument("--gateway", default=os.environ.get("ORION_GATEWAY_URL", "http://localhost:8210"))
    ap.add_argument("--bus-url", default=os.environ.get("ORION_BUS_URL"), help="Redis that holds Prime's saved state")
    ap.add_argument("--max-tokens", type=int, default=1600)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--queue-wait", type=float, default=900.0, help="how long one call keeps asking for a busy seat")
    ap.add_argument("--seat-wait", type=float, default=45.0, help="how long to wait for the pool's seat records at the end")
    ap.add_argument("--show-text", action="store_true", help="print event and claim text (private) to stdout")
    ap.add_argument("--out", help="save prompts, replies and pictures as JSON (mode 600)")
    args = ap.parse_args(argv)
    if args.turns and not args.bus_url:
        raise SystemExit("--turns needs Prime's concerns: set ORION_BUS_URL or --bus-url")

    call_gateway, default_dsn = _live_tools()
    result: dict[str, Any] = {"at": datetime.now(timezone.utc).isoformat(), "route": args.route}
    runs: list[Run] = []  # owned here, so what the chain did before an error is still saved
    seats: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    try:
        with connect(default_dsn()) as conn:
            newest = conn.execute(NEWEST_ROWS_SQL, {"kinds": sorted(ALLOWED_KINDS), "n": args.rows_per_kind}).fetchall()
            kinds = result["kinds"] = kind_report(newest, read_bodies(conn, newest))
            for k in kinds:
                why = f" {k['unreadable_reasons']}" if k["unreadable_reasons"] else ""
                print(f"{'ok  ' if k['ok'] else 'FAIL'} {k['kind']} [{k['source']}] readable {k['readable']}/{k['rows']}{why}"
                      + (f"\n       {k['text']}" if args.show_text and k["text"] is not None else ""))
            failed = [k["kind"] for k in kinds if not k["ok"]]
            print(f"\n{len(kinds)} kinds, {len(failed)} failed{': ' + ', '.join(failed) if failed else ''}")
            if args.turns:
                turns = list(reversed(conn.execute(TURNS_SQL, {"n": args.turns}).fetchall()))
                print(f"\nreplaying {len(turns)} turns on {args.route}" + (" (no model call)" if args.no_model else ""))

                def ask(prompt: str, corr: str) -> dict[str, Any]:
                    return call_gateway(args.gateway, args.route, prompt, max_tokens=args.max_tokens, timeout=args.timeout,
                                        queue_wait=args.queue_wait,
                                        headers={"X-Orion-Caller": CALLER, "X-Orion-Correlation-Id": corr})

                replay(conn, turns, load_prime_state(args.bus_url), None if args.no_model else ask,
                       lambda line: print(line, flush=True), runs)
                if not args.no_model:
                    seats = read_seats(conn, runs, args.seat_wait)
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        raise
    finally:
        if args.turns:
            result.update(summary=summarize(runs, seats), runs=[{**vars(r), "seat": seats.get(r.correlation_id)} for r in runs])
        if args.out:
            write_private(args.out, json.dumps(result, indent=2, default=str))
    stopped = None
    if args.turns:
        last = next((r for r in reversed(runs) if r.picture), None)
        if last and args.show_text:
            print(f"\nthe last picture ({last.as_of[:16]}):")
            for c in last.picture:
                print(f"- {c['claim_text']}  [{', '.join(x['source_kind'] for x in c['citations'])}]")
        print("\n" + json.dumps(result["summary"], indent=2))
        print("Concerns are the ones the saved Prime state still knows; see the limits at the top of this script.")
        stopped = None if args.no_model else unanswered(runs)
        if stopped:
            print(f"FAIL {stopped}")
    return 1 if failed or stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
