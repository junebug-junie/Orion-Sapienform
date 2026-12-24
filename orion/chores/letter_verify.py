"""Pure decisions for the live check of a merged letter fix. No Redis, HTTP, SQL, docker or clock.

When a pull request from a daily letter (orion/chores/letter_chore.py) merges, Prime may take on one turn that looks at the
running system and says whether the fix works: concern ``letter_verify:<letter date>:pr<number>:a<attempt>``. A no is a
no, and ends it. The turn ends in one of three lines, and "it works" counts only with a reference Hub can look up.

A fix that is not running yet is tried again: twice more, six hours apart, within two days of the merge. After that it
waits for a deploy, up to 14 days from the merge. Each deploy of a service the fix touches allows one more try, two at most.

``state_of`` works the whole state out from the stored ``letter_chore`` rows, so a lost Redis string loses no answer.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping, Optional
from uuid import NAMESPACE_URL, uuid5

from orion.chores.letter_chore import VERIFY_PREFIX as PREFIX
from orion.chores.letter_chore import VERIFY_SOURCE as SOURCE
from orion.chores.letter_chore import VERIFY_VERDICTS as VERDICTS
from orion.chores.letter_chore import _day, concern_id_for as fix_concern_id, has_lengths
from orion.chores.turn import dropped_without_take_on, merged_when
from orion.prime.state import CONCERN_TEXT_CAP, PrimeConcernV1
from orion.schemas.intention import INTENTION_CARRY_TAG, intention_correlation_id, intention_run_id

ROUTE = "letter_verify_chat"
HORIZON_SEC = 24 * 3600
TIMEOUT_SEC = 3600
RETRY = timedelta(hours=6)
RETRY_ATTEMPTS = 3
RETRY_WINDOW = timedelta(hours=48)
EXPIRES = timedelta(days=14)
# A turn taken on just before the 14 days end may still answer.
RUNNING_GRACE = timedelta(days=2)
MAX_REARMS = 2
MAX_ATTEMPTS = RETRY_ATTEMPTS + MAX_REARMS
# What ends one attempt. ``unverified_expired`` ends the whole check and names none.
ENDS = ("verified_fixed", "still_broken", "not_deployed", "verify_unclear", "verify_never_ran", "verify_refused")
# Curiosity is told about a confirmed fix only while it is news.
TELL_CURIOSITY = timedelta(hours=48)
SEND_AGAIN = timedelta(days=3)
# A yes or an answer that Hub could not count because of how it was written. The same look, written as the task says, can
# count, so it is offered once more. What Hub cannot see (other_machine, no_known_service) is the same the next time.
SLIPS = frozenset({"reply_malformed", "reply_empty", "evidence_none", "evidence_no_receipt", "evidence_not_whole",
                   "evidence_no_length", "evidence_no_table", "evidence_not_looked_up", "evidence_not_stored"})
QUERY_CAP = 300  # the harness keeps 500 characters of a command (reading_receipts): psql's own, and 5 for each ' in the query
BEFORE_DEPLOY = ("evidence_before_deploy", "the evidence is older than the containers that run the fix")

_REF = re.compile(r"letter_verify:(\d{4}-\d{2}-\d{2}):pr([1-9]\d{0,8}):a([1-9])")
_ENDINGS = (("verified_fixed", re.compile(r"^FIXED_CONFIRMED:\s*(\S.*)$")),
            ("not_deployed", re.compile(r"^NOT_DEPLOYED:\s*(\S.*)$")),
            ("still_broken", re.compile(r"^STILL_BROKEN:\s*(\S.*)$")))
_EVIDENCE = re.compile(r"^EVIDENCE:\s*(\S.*)$")
_DIG_ACT = re.compile(r"dig (?:--dig \S+ )?act (?:act:)?(\S+)")
_OWN_ROWS = re.compile(r"letter_(?:chore|verify|fix)|day[-_]letter", re.IGNORECASE)
# What is not a table after FROM: a quoted text, extract(x FROM y), IS DISTINCT FROM, a function call, a subquery.
_NOT_TABLES = re.compile(r"'(?:[^']|'')*'|\b(?:extract|substring|trim|overlay)\s*\([^()]*\bfrom\b|\bdistinct\s+from\b", re.IGNORECASE)
_READS_ROWS = re.compile(r'\b(?:from|join|table)\s+(?:only\s+)?[\w."]+(?![\w."]|\s*\()|^sql \\d\S*\s+\S', re.IGNORECASE)
UNSEEN = ":unseen"  # a touched service the rebuild plan of this machine does not name
SHARED = "shared-code"  # stands for the service when a fix changed only files of orion/ or config/ that no plan places
_ID_REF = re.compile(r"(act|experience|corr):(\S{6,200})")


# --- the concern --------------------------------------------------------------------------------


def event_ref(day: str, pr: int, attempt: int) -> str:
    return f"{PREFIX}{day}:pr{int(pr)}:a{int(attempt)}"


def parse_ref(ref: Optional[str]) -> Optional[tuple[str, int, int]]:
    """(letter date, pull request, attempt), or None when it is not a check's reference."""
    found = _REF.fullmatch(ref or "")
    if found is None or _day(found.group(1)) is None or int(found.group(3)) > MAX_ATTEMPTS:
        return None
    return found.group(1), int(found.group(2)), int(found.group(3))


def concern_id_for(day: str, pr: int, attempt: int) -> str:
    return hashlib.sha256(event_ref(day, pr, attempt).encode()).hexdigest()[:16]


def concern_text(day: str, pr: int) -> str:
    return (f"PR #{int(pr)}, my fix from the daily letter of {day}, is merged. Taking this on means looking at the running "
            "system and telling Juniper in chat whether it works. Prime chooses; a no is a no.")[:CONCERN_TEXT_CAP]


def concern_for(ref: str, now: datetime) -> PrimeConcernV1:
    day, pr, attempt = parse_ref(ref) or ("", 0, 0)
    return PrimeConcernV1(concern_id=concern_id_for(day, pr, attempt), text=concern_text(day, pr), event_ref=ref,
                          opened_at=now, last_evidence_at=now)


def decide(status: Any, *, letter_open: bool, known_ids: Iterable[str]) -> Optional[str]:
    """The check to offer, or None. Any answer that is not a clean read offers nothing."""
    if letter_open or not isinstance(status, dict):
        return None
    ref = status.get("verify")
    parts = parse_ref(ref) if isinstance(ref, str) else None
    return ref if parts is not None and concern_id_for(*parts) not in set(known_ids) else None


def worth_sending(first_sent: datetime, now: datetime) -> bool:
    """A moment Hub did not store is sent again this long. It may answer that the attempt is not open, for good."""
    return now - first_sent < SEND_AGAIN


def refusal_from_answer(state: Any, intentions: Any, answer: Any) -> Optional[str]:
    """The check a seated concern named, when this answer drops it without taking it on. That is a no."""
    return next((ref for c in dropped_without_take_on(state, intentions, answer)
                 if parse_ref(ref := getattr(c, "event_ref", None)) is not None), None)


# --- the state, from the stored rows ------------------------------------------------------------


def _when(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return merged_when(value) if isinstance(value, str) else None


def state_of(rows: Iterable[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """The check of one letter's fix, from that letter's rows oldest first. None until its pull request is merged.

    ``status``: pending (offer ``attempt`` from ``next_offer_at``), offered, taken, waiting_deploy, or how it ended.
    """
    rows = list(rows)
    done = next((r for r in rows if r.get("verdict") == "done"), None)
    merged_at = _when((done or {}).get("merged_at"))
    if done is None or merged_at is None:
        return None
    st: dict[str, Any] = {"status": "pending", "attempt": 1, "next_offer_at": merged_at, "merged_at": merged_at,
                          "sha": done.get("merge_commit_sha") or "", "pr_url": done.get("pr_url") or "",
                          "pr": int(done.get("pr_number") or 0), "rearms": 0, "taken_at": None, "tried_at": None, "ended_at": None, "summary": "", "evidence": "", "result_chars": None,
                          "slipped": False, "slip": ""}
    for row in rows:
        verdict = row.get("verdict")
        if verdict not in VERDICTS:
            continue
        attempt, at = int(row.get("attempt") or st["attempt"]), _when(row.get("occurred_at")) or merged_at
        if attempt < st["attempt"]:
            continue  # a late row of an earlier attempt says nothing about this one
        if attempt > st["attempt"] and st["status"] == "waiting_deploy":
            st["rearms"] += 1
        st["attempt"] = attempt
        if verdict == "verify_offered":
            if st["status"] in ("pending", "waiting_deploy"):
                st["status"] = "offered"
        elif verdict == "verify_taken":
            if st["status"] in ("pending", "offered", "waiting_deploy"):
                st.update(status="taken", taken_at=at)
        elif verdict == "not_deployed":
            # When that turn began to look: a deploy from its time in the GPU queue is one it saw.
            st.update(summary=row.get("reason") or "", tried_at=_when(row.get("looked_at")) or st["taken_at"])
            if attempt < RETRY_ATTEMPTS and at + RETRY < merged_at + RETRY_WINDOW:
                st.update(status="pending", attempt=attempt + 1, next_offer_at=at + RETRY)
            else:
                st.update(status="waiting_deploy", next_offer_at=None)
            st.update(not_deployed_attempt=attempt, slip="")
        elif (verdict == "verify_unclear" and row.get("cause") in SLIPS and not st["slipped"] and attempt < MAX_ATTEMPTS
              and at + RETRY < merged_at + EXPIRES):
            st.update(status="pending", attempt=attempt + 1, next_offer_at=at + RETRY, slipped=True, slip=row.get("reason") or "")
        else:
            st.update(status=verdict, ended_at=at, summary=row.get("reason") or "", evidence=row.get("evidence") or "",
                      result_chars=row.get("result_chars"))
    return st


def attempt_end(rows: Iterable[Mapping[str, Any]], attempt: int) -> Optional[dict[str, Any]]:
    """The stored row that ended this attempt, or None while it has none."""
    return next((dict(r) for r in rows if r.get("verdict") in ENDS and r.get("attempt") == attempt), None)


def answerable(st: Mapping[str, Any], attempt: int, *, rearm_attempt: Any = None) -> bool:
    """Prime can answer for this attempt: it is the current one, or the one a deploy just allowed."""
    if st["status"] == "waiting_deploy":
        return attempt == st["attempt"] + 1 == rearm_attempt
    return attempt == st["attempt"] and st["status"] in ("pending", "offered", "taken")


def is_over(st: Mapping[str, Any], now: datetime) -> bool:
    """The 14 days are gone and nothing confirmed the fix. A turn that is running gets two days more."""
    limit = st["merged_at"] + EXPIRES + (RUNNING_GRACE if st["status"] == "taken" else timedelta(0))
    return st["status"] in ("pending", "offered", "taken", "waiting_deploy") and now >= limit


def due(st: Mapping[str, Any], now: datetime) -> bool:
    return st["status"] == "pending" and st["next_offer_at"] is not None and now >= st["next_offer_at"] and not is_over(st, now)


def rearmed(st: Mapping[str, Any], *, deployed: bool, now: datetime) -> Optional[int]:
    """The next attempt when a deploy allows one, else None."""
    if (st["status"] != "waiting_deploy" or not deployed or st["rearms"] >= MAX_REARMS or st["attempt"] >= MAX_ATTEMPTS
            or is_over(st, now)):
        return None
    return int(st["attempt"]) + 1


def deploy_paths(paths: Iterable[str]) -> tuple[list[str], list[str]]:
    """(paths a new image or a mounted file can carry, compose files). Tests, evals and prose reach no container."""
    kept = [p for p in dict.fromkeys(paths) if not p.startswith(("-", "docs/")) and not p.endswith((".md", ".env_example"))
            and not p.rsplit("/", 1)[-1].startswith(".")
            and not {"tests", "evals"} & set(p.split("/")[:-1])]
    compose = [p for p in kept if p.rsplit("/", 1)[-1].startswith("docker-compose")]
    return [p for p in kept if p not in compose], compose


def unseen_services(paths: Iterable[str], planned: Iterable[str]) -> list[str]:
    """Services whose own files changed and that the rebuild plan does not name: they run on another machine, or are
    left out of every plan and may still run here. A migration is applied by the pull."""
    names = {p.split("/")[1] for p in paths if p.startswith("services/") and p.count("/") > 1 and not p.endswith(".sql")}
    return sorted(f"{name}{UNSEEN}" for name in names - set(planned))


def unplaced(paths: Iterable[str]) -> bool:
    """Shared code or config is among them. When no plan names a service for it, nobody knows where it runs. A script or a
    migration is used from the checkout, so its pull is its deploy."""
    return any(p.startswith(("orion/", "config/")) for p in paths)


def running_since(builds: Iterable[tuple[str, datetime, datetime]], services: Iterable[str], *,
                  pulled_at: datetime) -> Optional[datetime]:
    """When the last touched service started with the fix, or None while one of them does not run it.

    ``builds``: (service, image built, container created). A restart changes neither, so it does not count. A build from
    before the pull has the old code. A service named ``<name>:recreate`` gets no new image: a new container is enough."""
    builds, started = list(builds), []
    for service in services:
        name, _, recreate = service.partition(":")
        new = [created for other, built, created in builds if other == name and (created if recreate else built) > pulled_at]
        if not new:
            return None
        started.append(max(new))
    return max(started, default=None)


# --- the turn -----------------------------------------------------------------------------------


def start_correlation_id(pr: int, attempt: int) -> str:
    """Its own id: the delivery check looks for the findings by the order's id, and must not find this instead."""
    return str(uuid5(NAMESPACE_URL, f"letter-verify-start:{int(pr)}:a{int(attempt)}"))


def start_notice(day: str, pr: int, attempt: int) -> str:
    again = "" if attempt == 1 else f" This is try {attempt}."
    return (f"From Hub: Orion took on a live check of PR #{pr} (a fix from the daily letter of {day}), which is merged.{again} "
            "What they find comes into this chat.")


def end_correlation_id(pr: int, attempt: int) -> str:
    return str(uuid5(NAMESPACE_URL, f"letter-verify-end:{int(pr)}:a{int(attempt)}"))


def end_notice(day: str, pr: int, reason: str) -> str:
    return (f"From Hub: the live check of PR #{pr} (a fix from the daily letter of {day}) ended without an answer: {reason}. "
            "Whether the fix works is not known, and Hub does not offer this check again.")


def carry_instructions(day: str, pr: int, attempt: int, *, why: str, pr_url: str, title: str, sha: str,
                       merged_at: str, slip: str = "") -> str:
    why_s = " ".join(str(why or "").split()) or "(no why)"
    slip_s = f"The last try could not be counted: {' '.join(slip.split())}. Look again, and write the end as below.\n" if slip else ""
    return (
        f"You took this on: PR #{pr}, your fix from the daily letter of {day}, is merged. Find out whether it works on the "
        "running system.\n"
        f"Why you took it on: {why_s}\n\n"
        f"The pull request: {pr_url}\nTitle: {' '.join(title.split()) or '(not read)'}\n"
        f"Merge commit: {sha or '(not read)'}, merged at {merged_at}. This is try {attempt}.\n{slip_s}\n"
        "1. Read what the pull request changed, and what should be different in the running system because of it.\n"
        "2. Look at the running system: a row, an act, an experience or a turn made AFTER the running services got the "
        "merge, that shows the new behavior, or the old one. Code, a passing test or a merged branch is not proof. An empty result is not proof.\n"
        "3. A merge is not a deploy. If the running services do not have the change yet, say NOT_DEPLOYED. Hub looks at the "
        "containers too: a FIXED_CONFIRMED from before the deploy is stored as not deployed.\n"
        "Change nothing: no deploy, no restart, no new pull request. If it is still broken, say so; Juniper decides what is next.\n\n"
        "Your reply is posted in Juniper's Hub chat. Write to her: what you looked at, what you saw, and what it means.\n\n"
        "The last line of your reply is exactly one of:\n"
        "FIXED_CONFIRMED: <one line, technical>\n"
        "NOT_DEPLOYED: <one line>\n"
        "STILL_BROKEN: <one line, technical>\n\n"
        "FIXED_CONFIRMED needs this line directly above it, with ONE reference:\n"
        "EVIDENCE: act:<act id> | experience:<event id> | corr:<correlation id> | dig <arguments> | sql <query>\n"
        "Hub checks it. It must not be this check's own record. An id must be newer than the containers that run the fix, and must appear in a dig or a "
        "psql \"$ORION_CURIOSITY_PG_DSN\" command you ran yourself in this turn. For dig and sql, repeat the arguments or "
        f"the query exactly as you ran it (under {QUERY_CAP} characters), as the only command of its Bash call: no pipe "
        "(no | head), no redirect (no 2>&1), not in the background. To see less, put a LIMIT in the query. A query must read a table (or be \\d <table>). A dig or a query with letter_chore, letter_verify, letter_fix or "
        "day_letter in it does not count, and nor does a letter named by its id; for a fix of that code, name an act. Without that, the answer is unclear. Name an id when you can: Hub can "
        "look up when that record was made, and it cannot do that for a query.\n\n"
        "Do not close or change a :Prior about this bug in this turn, also not when you say FIXED_CONFIRMED. Hub judges the "
        "evidence after your reply. When it counts, a curiosity run of yours is asked whether something you believed because of "
        "the old bug needs another look, and you decide there."
    )


# --- the evidence gate --------------------------------------------------------------------------


def read_reply(text: str) -> dict[str, Any]:
    """Only the last non-empty line counts, and the evidence only directly above it."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    for kind, pattern in _ENDINGS:
        found = pattern.match(lines[-1]) if lines else None
        if found:
            above = _EVIDENCE.match(lines[-2]) if len(lines) > 1 else None
            return {"kind": kind, "reason": " ".join(found.group(1).split()),
                    "evidence": " ".join(above.group(1).split()) if above else ""}
    return {"kind": "verify_unclear", "evidence": "", "cause": "reply_malformed" if lines else "reply_empty",
            "reason": "the reply did not end with FIXED_CONFIRMED, NOT_DEPLOYED or STILL_BROKEN"}


def evidence_id(ref: str) -> Optional[tuple[str, str]]:
    """("act" | "experience" | "corr", id), or None."""
    found = _ID_REF.fullmatch(ref or "")
    return (found.group(1), found.group(2)) if found else None


def _command_args(url: Any) -> tuple[str, Any]:
    """What one stored command asked: ("dig", its arguments), ("sql", its one query), or ("", None)."""
    from orion.dig.invocation import is_direct_dig_argv, shell_tokens

    argv = shell_tokens(str(url or "")) or []
    if is_direct_dig_argv(argv):
        return "dig", argv[argv.index("orion.dig") + 1:]
    if argv and argv[0].rsplit("/", 1)[-1] == "psql":
        queries = [argv[i + 1] for i, tok in enumerate(argv[:-1])
                   if tok == "--command" or (tok.startswith("-") and not tok.startswith("--") and tok.endswith("c"))]
        queries += [tok.split("=", 1)[1] for tok in argv if tok.startswith("--command=")]
        if len(queries) == 1:
            return "sql", " ".join(queries[0].split()).rstrip("; ")
    return "", None


def _ran(ref: str, receipts: Iterable[Any]) -> list[Mapping[str, Any]]:
    """Every receipt of the named dig or query, whether or not it can carry a verdict."""
    from orion.dig.invocation import shell_tokens

    kind, _, rest = (ref or "").partition(" ")
    if kind not in ("dig", "sql") or not rest.strip():
        return []
    wanted: Any = (shell_tokens(rest) or []) if kind == "dig" else " ".join(rest.split()).rstrip("; ")
    return [row for row in receipts if isinstance(row, Mapping) and _command_args(row.get("url")) == (kind, wanted)] if wanted else []


def command_receipt(ref: str, receipts: Iterable[Any]) -> Optional[int]:
    """How much output the named dig or query gave in this turn, or None when no receipt of it can carry a verdict.

    ``result_chars`` is there only when the command was the whole Bash call and the turn's own."""
    for row in _ran(ref, receipts):
        chars = row.get("result_chars")
        if type(chars) is int and chars >= 1 and not row.get("result_error_lines"):
            return chars
    return None


def refused_command(ref: str, receipts: Optional[list[Any]]) -> tuple[str, str]:
    """(cause, reason) when ``command_receipt`` found nothing to count. ``receipts`` None: the record holds no list of them."""
    if receipts is None:
        return "receipts_missing", "the turn's record does not say what it ran"
    if not _ran(ref, receipts):
        return "evidence_no_receipt", "no command of this turn matches its evidence"
    if not has_lengths(receipts):
        return "evidence_no_length", "no receipt of this turn says how much its commands gave"
    return "evidence_not_whole", "the command it named ran, but not alone, or with an error in its output"


def looked_up(ident: str, receipts: Iterable[Any]) -> bool:
    """The id appears, whole, in a command this turn ran."""
    whole = re.compile(rf"(?<![\w:.-])(?:(?:act|experience|corr):)?{re.escape(ident)}(?![\w:.-])")
    return any(isinstance(row, Mapping) and whole.search(str(row.get("url") or "")) for row in receipts)


def chain_ids(day: str, pr: int) -> set[str]:
    """Every id of the fix and of its checks. None of them can be proof that the fix works."""
    concerns = [fix_concern_id(day), *(concern_id_for(day, pr, k) for k in range(1, MAX_ATTEMPTS + 1))]
    return {x for cid in concerns for x in (cid, intention_run_id(cid), intention_correlation_id(cid))} | {
        notice(pr, k) for notice in (start_correlation_id, end_correlation_id) for k in range(1, MAX_ATTEMPTS + 1)}


def own_record(ref: str, own: Iterable[str]) -> bool:
    """This dig or query reads the check's own story: an id of it, the rows that letter fixes and checks write, or the
    letters themselves, which say what was wrong and never that it works."""
    return bool(_OWN_ROWS.search(ref)) or any(x in ref for x in own)


def reads_nothing(ref: str) -> bool:
    """A query that names no table, such as ``sql SELECT 1``: it gives output and says nothing about the running system.
    ``\\d <table>`` reads one. A WITH that is made of constants is not seen through."""
    return ref.startswith("sql ") and _READS_ROWS.search(_NOT_TABLES.sub(" ", ref)) is None


def names_a_record(evidence: str) -> bool:
    """The evidence is one stored record, so Hub knew when it was made. A query or another dig is not dated."""
    return evidence_id(evidence) is not None or opened_act(evidence) is not None


def opened_act(ref: str) -> Optional[str]:
    """The act that ``dig act <id>`` opens. It is held to the same rules as ``act:<id>``."""
    found = _DIG_ACT.fullmatch(ref or "")
    return found.group(1) if found else None


def workflow_of(concern_id: str) -> str:
    return f"{INTENTION_CARRY_TAG}:{concern_id}"


def id_refusal(ident: str, row: Optional[Mapping[str, Any]], *, merged_at: datetime, since: datetime,
               receipts: Iterable[Any], chain: Iterable[str]) -> Optional[tuple[str, str]]:
    """(cause, reason) when a stored row cannot be the evidence, else None. ``since``: when the fix started to run here. ``row``: its time ``at`` and every id it carries, ``text``."""
    if row is None:
        return "evidence_not_stored", "the evidence id is not stored anywhere"
    at = _when(row.get("at"))
    if at is None or at <= merged_at:
        return "evidence_before_merge", "the evidence is from before the merge"
    if not looked_up(ident, receipts):
        return "evidence_not_looked_up", "the evidence id is in no command this turn ran"
    text = f"{ident} {row.get('text') or ''}"
    if any(own in text for own in chain):
        return "evidence_own_record", "the evidence is this check's own record"
    return BEFORE_DEPLOY if at <= since else None


# --- the verdict --------------------------------------------------------------------------------

_WORDS = {"verified_fixed": "verified fixed", "still_broken": "still broken", "verify_unclear": "unclear",
          "verify_never_ran": "never ran"}


def delivery_detail(kind: str, reason: str, *, attempt: int) -> str:
    """Hub's answer, and the note on Prime's act. Each verdict starts with its own words."""
    head = f"not deployed (attempt {attempt})" if kind == "not_deployed" else _WORDS.get(kind, "unclear")
    return f"{head}: {reason or 'no reason given'}"


def close_from_detail(detail: Optional[str]) -> dict[str, Any]:
    """How Prime's act closes. A clear yes or a clear no about the running system produced something."""
    good = str(detail or "").startswith(("verified fixed: ", "still broken: "))
    return {"outcome": "carried" if good else "not_carried", "produced": good}


def focus_question(pr: int, summary: str, evidence: str) -> str:
    said = ("is confirmed fixed on the running system" if names_a_record(evidence)
            else "was reported fixed on the running system, by you, from a command Hub could not date")
    return f"PR #{pr} {said}: {summary} Does anything you believed because of the old bug need another look?"


def focus_why(day: str, evidence: str, chars: Any = None) -> str:
    size = f" ({chars} characters of output)" if type(chars) is int else ""
    held = ("Hub checked that this record is newer than the deploy, not that it shows the fix." if names_a_record(evidence)
            else "Hub checked only that the command ran and gave output. Look for yourself before you change a belief.")
    return f"The live check of the fix from the daily letter of {day} said it works. Evidence: {evidence}{size}. {held}"


__all__ = [
    "ENDS", "HORIZON_SEC", "MAX_ATTEMPTS", "MAX_REARMS", "PREFIX", "ROUTE", "SOURCE", "TELL_CURIOSITY", "TIMEOUT_SEC",
    "VERDICTS", "answerable", "attempt_end", "carry_instructions", "chain_ids", "close_from_detail", "command_receipt", "concern_for", "concern_id_for", "decide", "delivery_detail", "end_correlation_id", "end_notice",
    "BEFORE_DEPLOY", "deploy_paths", "due", "event_ref", "evidence_id", "focus_question", "focus_why", "id_refusal", "is_over", "looked_up", "names_a_record", "opened_act", "own_record", "reads_nothing", "refused_command",
    "parse_ref", "read_reply", "rearmed", "refusal_from_answer", "running_since", "start_correlation_id", "start_notice", "state_of", "SHARED", "SLIPS", "UNSEEN", "unplaced", "unseen_services",
    "workflow_of", "worth_sending",
]
