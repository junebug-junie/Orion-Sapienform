"""Prime's work agenda in plain words, for a person or for Orion to read (issue #5158, task D8). Pure: no reads, no clock.

The Hub panel (services/orion-hub/scripts/prime_agenda_routes.py) and ``dig mind-now``, ``dig thread`` (orion/dig/mind.py) both print what
``view`` returns, so the words are written once. It decides nothing: which finding counts and which share a source comes from
orion/prime/agenda.py.

A finding's label names records by their id. ``words_sql`` reads what those records are about, with whatever read login the caller has, and
``say`` puts the words in place of the ids. A record without words keeps its kind and the start of its id.
"""

from __future__ import annotations

import re
import uuid
from typing import Any, Iterable, Mapping, Optional

from orion.prime.agenda import SUPPORTS_TO_RIPEN, ripe_threads, support_groups
from orion.schemas.agenda import AgendaDirectionV1, AgendaItemV1, AgendaThreadV1, AgendaWorkV1, CommissionedLookV1, PrimeAgendaV1

WORDS_CAP = 110
WORDS_REFS_MAX = 3000   # refs asked for in one read
REF_IN_LABEL = re.compile(r"(?<![\w:])[a-z][a-z_]*:[^\s“”]+")

READY = {
    "thread:support": "Ready: findings from {n} separate sources point at it.",
    "thread:contradiction": "Ready: one finding speaks against something Orion holds now.",
    "thread:investigation_closed": "Ready: an investigation of it has finished.",
}
NOT_COUNTED = {
    "started_by_prime": "it comes from a look Prime asked for",
    "names_prime_act": "something Prime did explains it",
    "grading_unknown": "nobody knows yet whether one of Orion's own acts caused it",
    "not_independent": "its cause was found",
    "nothing_checked": "there was no act to check it against",
    "set_aside": "it was set aside",
    "accepted": "it was accepted as normal",
    "expired": "it ran out of time",
    "own_echo": "it came out of this same thread",
}
ANSWERED = {"keep": "keep it", "set_aside": "set it aside", "join": "join it with another thread", "split": "split it off",
            "accept": "accept it as normal", "narrow": "look at less", "widen": "look wider", "stop": "stop looking"}
OUTCOME = {"kept": "kept", "set_aside": "set aside", "accepted": "accepted as normal", "expired": "ran out of time",
           "no_room": "dropped, there was no room", "done": "the look ended", "refused": "refused"}
LOOK = {"asked": "no explorer has taken it yet", "admitted": "an explorer has taken it", "refused": "refused", "done": "ended",
        "expired": "ran out of time"}
WORK = {"asked": "no run has answered for it yet", "running": "under way", "refused": "refused", "failed": "failed", "connected": "connected",
        "not_connected": "not connected", "unclear": "still unclear", "support": "the replicant supports it", "challenge": "the replicant challenges it",
        "refuse": "the replicant refuses it"}
DROPPED = {"open_items": "open findings", "closed_items": "answered findings", "threads": "threads", "looks": "looks Prime asked for",
           "work": "investigations and reviews Prime asked for",
           "directions": "older answers", "refused": "refused answers", "splits": "notes that two threads were split",
           "looked_at": "ids of findings already looked at"}


# --- refs in words ---------------------------------------------------------------------------------------------------------------


def plain(ref: str, words: Mapping[str, str] = {}) -> str:
    """The words of a record, or its kind and the start of its id."""
    if words.get(ref):
        return f"“{words[ref]}”"
    kind, _, rest = ref.partition(":")
    if kind == "chronicle" and rest:    # a sentinel's region: every record of one kind
        return f"the “{rest.replace('_', ' ')}” records"
    rest = rest.removeprefix(f"{kind}-")
    return f"{kind.replace('_', ' ')} {rest if len(rest) <= 24 else rest[:8]}".strip()


def named_in(label: str) -> list[str]:
    """The records a label names by their id. They can be more than the finding's own refs: the record that joins two others is not one."""
    return [m.rstrip(".,;:") for m in REF_IN_LABEL.findall(label)]


def say(label: str, refs: Iterable[str], words: Mapping[str, str] = {}) -> str:
    """The label with each record in words. A label is cut at a fixed length, so its last ref can be a piece of one."""
    refs = set(refs)
    head, _, last = label.rpartition(" ")
    whole = next((r for r in sorted(refs) if len(last) >= 8 and ":" in last and r != last and r.startswith(last)), None)
    cut = whole is not None and last not in refs
    if cut:
        label = head
    names = sorted(refs | set(named_in(label)), key=len, reverse=True)
    if names:
        label = re.sub("|".join(map(re.escape, names)), lambda m: plain(m.group(0), words), label)
    return f"{label} {plain(whole, words)} ..." if cut else label


def refs_of(agenda: PrimeAgendaV1, thread_id: Optional[str] = None) -> list[str]:
    """Every ref ``view`` can print, or ``thread_view`` for one thread."""
    of = lambda x: thread_id is None or x.thread_id == thread_id  # noqa: E731
    out = [r for t in agenda.threads if of(t) and (thread_id or t.state != "closed") for r in t.core_refs]
    out += [r for k in agenda.looks if of(k) for r in (k.start_ref, *k.prefer_refs, *k.avoid_refs)]
    out += [r for w in agenda.work if of(w) for r in (*w.refs_for, *w.refs_against)]
    for i in sorted(filter(of, agenda.items), key=lambda i: (i.state == "open", i.opened_at), reverse=True):
        out += [*i.refs, *named_in(i.label), *(i.direction.prefer_refs + i.direction.avoid_refs if i.direction else [])]
    return list(dict.fromkeys(out))


def words_sql(refs: Iterable[str]) -> Optional[str]:
    """One read-only query: ref, words. None: none of the refs can have words. The values are written into the text, because one caller
    has only psql; a ref with a backslash or a control character is left out."""
    refs = [r for r in refs if chr(92) not in r and r.isprintable()][:WORDS_REFS_MAX]
    if not refs:
        return None

    def array(values: Iterable[str], kind: str) -> str:
        return "ARRAY[" + ",".join("'" + v.replace("'", "''") + "'" for v in values) + f"]::{kind}[]"

    def ids(kind: str) -> list[str]:
        return [r.split(":", 1)[1] for r in refs if r.startswith(kind + ":")]

    def is_uuid(text: str) -> bool:
        try:
            return str(uuid.UUID(text)) == text
        except ValueError:
            return False

    parts = [f"""SELECT event_id AS ref, coalesce(nullif(btrim(label), ''), replace(source_kind, '_', ' ') || ' of '
       || to_char(occurred_at AT TIME ZONE 'America/Denver', 'Mon FMDD, HH24:MI')) AS words, 1 AS rank
FROM temporal_self_event WHERE event_id = ANY({array(refs, 'text')})"""]
    if memories := [m for m in ids("memory_episode") if is_uuid(m)]:
        parts.append(f"SELECT 'memory_episode:' || memory_id, CASE status WHEN 'active' THEN '' WHEN 'superseded' THEN '(replaced) ' ELSE '(' || status || ') ' END || statement, 0 "
                     f"FROM episode_memory WHERE memory_id = ANY({array(memories, 'uuid')})")
    if things := ids("referent"):
        parts.append(f"SELECT 'referent:' || node_id, min(referent_key), 0 FROM episode_memory_referent WHERE node_id = ANY({array(things, 'text')}) GROUP BY 1")
    if turns := ids("chat_turn"):
        parts.append(f"SELECT 'chat_turn:' || correlation_id, 'chat: ' || left(prompt, 200), 0 FROM chat_history_log WHERE correlation_id = ANY({array(turns, 'text')}) "
                     "AND btrim(coalesce(prompt, '')) <> ''")
    # One line for each record: psql's own notes are told from rows by how a line starts.
    return "SELECT DISTINCT ON (ref) ref, regexp_replace(words, '[[:space:]]+', ' ', 'g') AS words FROM (" + " UNION ALL ".join(parts) + ") w ORDER BY ref, rank"


def words_of(rows: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """The rows of ``words_sql`` as ref -> words."""
    out = {}
    for row in rows:
        ref, text = str(row["ref"]), " ".join(str(row["words"] or "").split())
        if ref.startswith("referent:"):     # role:name
            role, _, name = text.partition(":")
            text = f"PR #{name}" if role == "pr" else name if role == "file" else (name or role).replace("-", " ")
        if text:
            out[ref] = text if len(text) <= WORDS_CAP else text[:WORDS_CAP - 3] + "..."
    return out


# --- the agenda ----------------------------------------------------------------------------------------------------------------------


def _answer(d: Optional[AgendaDirectionV1], words: Mapping[str, str]) -> Optional[dict[str, Any]]:
    if d is None:
        return None
    return {"by": d.by.capitalize(), "action": d.action, "said": ANSWERED[d.action], "reason": d.reason, "at": d.at,
            "look_first": [plain(r, words) for r in d.prefer_refs], "leave_out": [plain(r, words) for r in d.avoid_refs], "only": list(d.domains)}


def _open_to_answer(i: AgendaItemV1) -> bool:
    return i.kind == "finding" and (i.state == "open" or i.outcome == "kept")


def _ended(i: AgendaItemV1) -> Optional[dict[str, Any]]:
    return None if i.state == "open" else {"outcome": i.outcome, "how": OUTCOME[i.outcome], "reason": i.reason, "at": i.closed_at}


def waits_for(t: AgendaThreadV1) -> str:
    """Why it is ready, or what it waits for."""
    if t.state == "closed":
        return "Closed: nothing in it waits for an answer."
    if t.state == "ripe":
        return READY[t.ripe_reason].format(n=t.support_count)
    against = " One finding in it contradicts an older record, but about nothing Orion holds now." if t.contradiction is None and any(
        s.kind == "contradiction" and s.no_support is None for s in t.supports) else ""
    if t.taken_up_at:
        return "Prime has seen it. It waits for something new: a finding from another source, or one that speaks against something Orion holds." + against
    return (f"It waits for findings from {SUPPORTS_TO_RIPEN} separate sources. "
            + (f"It has {t.support_count}." if t.support_count else "None of its findings counts yet.") + against)


def thread_view(t: AgendaThreadV1, items: Mapping[str, AgendaItemV1], words: Mapping[str, str]) -> dict[str, Any]:
    mine = [items[x] for x in t.item_ids if x in items and items[x].kind == "finding"]
    label = {i.finding_id: say(i.label, i.refs, words) for i in mine}
    supports = {s.finding_id: s for s in t.supports}
    groups = [[s.finding_id for s in g] for g in support_groups(t.supports)]
    rows = []
    for i in sorted(mine, key=lambda i: i.n, reverse=True):
        s = supports.get(i.finding_id)
        group = next((n for n, g in enumerate(groups, 1) if i.finding_id in g), None)
        rows.append({
            "item_id": i.item_id, "finding_id": i.finding_id, "label": label[i.finding_id], "at": i.opened_at, "can_answer": _open_to_answer(i),
            "changed_region": i.region_id is not None, "kind": s.kind if s else None, "source": group,
            "not_counted": NOT_COUNTED[s.no_support] if s and s.no_support else None,
            "same_source_as": [label.get(f, f"finding {f}") for f in (groups[group - 1] if group else []) if f != i.finding_id],
            "new_to_prime": bool(s and not s.seen), "answer": _answer(i.direction, words), "ended": _ended(i),
            "closed_unanswered": i.prime_answer == "none_before_close"})
    open_ = [i for i in mine if _open_to_answer(i)] if t.state != "closed" else []
    can = ["keep", "set_aside", "narrow", "widen", "stop"] if open_ else []
    if any(i.region_id for i in open_):
        can.append("accept")
    if len(open_) > 1:
        can.append("split")
    return {"thread_id": t.thread_id, "state": t.state, "ready": t.state == "ripe", "why": waits_for(t), "support_count": t.support_count,
            "about": [{"ref": r, "words": plain(r, words)} for r in t.core_refs], "opened_at": t.opened_at, "ready_since": t.ripe_at,
            "seen_by_prime_at": t.taken_up_at, "findings": rows, "can": can}


def look_view(k: CommissionedLookV1, agenda: PrimeAgendaV1, words: Mapping[str, str]) -> dict[str, Any]:
    item = next((i for i in agenda.items if i.kind == "request" and i.request_id == k.request_id), None)
    found = [say(i.label, i.refs, words) for i in agenda.items if i.kind == "finding" and i.request_id == k.request_id]
    return {"request_id": k.request_id, "why": k.why, "start": plain(k.start_ref, words), "start_ref": k.start_ref, "state": k.state,
            "became": LOOK[k.state], "reason": k.reason, "asked_at": k.asked_at, "ended_at": k.ended_at, "thread_id": k.thread_id,
            "findings": found, "answer": _answer(item.direction if item else None, words),
            "can": ["narrow", "widen", "stop"] if item and item.state == "open" else []}


def work_view(w: AgendaWorkV1, words: Mapping[str, str]) -> dict[str, Any]:
    return {"request_id": w.request_id, "kind": "investigation" if w.ask == "investigate" else "review", "question": w.question, "state": w.state,
            "became": WORK.get(w.outcome, w.outcome) if w.state == "done" else WORK[w.state],
            "waits_for": w.waits_for, "reason": w.reason, "says": w.words, "rests_on": [plain(r, words) for r in w.refs_for],
            "against": [plain(r, words) for r in w.refs_against], "still_open": list(w.still_open), "false_if": w.would_be_false_if,
            "curiosity_question": w.curiosity_question, "asked_at": w.asked_at, "ended_at": w.ended_at, "seen_by_prime_at": w.seen_at,
            "thread_id": w.thread_id}


def view(agenda: PrimeAgendaV1, words: Mapping[str, str] = {}) -> dict[str, Any]:
    """The whole agenda: what is ready first, then what Prime saw, then what is forming."""
    items = {i.item_id: i for i in agenda.items}
    live = [t for t in agenda.threads if t.state != "closed"]
    rest = sorted((t for t in live if t.state != "ripe"), key=lambda t: (t.state == "taken_up", t.support_count, t.as_of), reverse=True)
    threads = [thread_view(t, items, words) for t in [*ripe_threads(agenda), *rest]]
    for t in threads:
        if len(threads) > 1 and t["can"]:
            t["can"].append("join")
    in_view = {t.thread_id for t in live}
    over = sorted((i for i in agenda.items if i.kind == "finding" and i.state != "open" and i.thread_id not in in_view),
                  key=lambda i: i.closed_at, reverse=True)
    labels = {t["thread_id"]: t["findings"][0]["label"] for t in threads if t["findings"]}
    looks = sorted(agenda.looks, key=lambda k: (k.state in ("asked", "admitted"), k.asked_at), reverse=True)
    work = [work_view(w, words) for w in sorted(agenda.work, key=lambda w: w.asked_at, reverse=True)]
    return {
        **({"work": work} if work else {}),
        "as_of": agenda.as_of, "threads": threads, "looks": [look_view(k, agenda, words) for k in looks],
        "over": [{"finding_id": i.finding_id, "label": say(i.label, i.refs, words), "ended": _ended(i), "answer": _answer(i.direction, words),
                  "closed_unanswered": i.prime_answer == "none_before_close"} for i in over],
        "refused": [{"by": r.answer.by.capitalize(), "action": r.answer.action, "said": ANSWERED[r.answer.action], "reason": r.answer.reason,
                     "why": r.why, "at": r.at, "about": labels.get(r.answer.thread_id or "")} for r in reversed(agenda.refused)],
        "dropped": [{"what": DROPPED.get(k, k.replace("_", " ")), "n": n} for k, n in sorted(agenda.dropped.items()) if n]}


__all__ = ["ANSWERED", "DROPPED", "LOOK", "NOT_COUNTED", "OUTCOME", "READY", "WORK", "look_view", "named_in", "plain", "refs_of", "say", "thread_view", "view",
           "waits_for", "words_of", "words_sql", "work_view"]
