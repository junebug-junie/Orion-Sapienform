"""Prime's frame section WHAT YOUR PROCESSES ARE DOING (issue #5158, task D5): what the explorers and sentinels did, what has gathered, and what
waits for an answer. Pure: the reads are in services/orion-mind/app/process_reads.py.

Design: docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, section 9. Every number is counted from rows read for this thought. A part
with nothing in it says so. A part that could not be read says that, and is never counted as steady, calm or empty.

``shown`` is what the section really printed: an answer may touch only those threads and findings, and a look may start only from those refs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Collection, Mapping, Optional, Sequence

from orion.prime.agenda import WORK_OPEN, ripe_threads
from orion.prime.agenda_view import named_in, say
from orion.schemas.agenda import AgendaItemV1, AgendaThreadV1, AgendaWorkV1, PrimeAgendaV1

HEADER = "WHAT YOUR PROCESSES ARE DOING"
WINDOW_HOURS = 6
WARM_SHOWN, LOOKS_SHOWN, THREADS_SHOWN, ITEMS_SHOWN, REFS_SHOWN, REGIONS_SHOWN = 6, 4, 6, 3, 3, 5
LABEL_SHOWN = 160
SECTION_MAX = 9000
# Characters of a finding, of one record's words in it, and of the words beside a thing a thread is about. The first that fits SECTION_MAX is used.
THREAD_SIZES = ((260, 60, 90), (160, 40, 60), (110, 30, 0))
LONG_CHANGED = timedelta(hours=24)
WORK_SHOWN, WORK_REFS = 3, 3        # investigations and reviews; the records of one, on each side

# Said to Prime, short. orion/prime/agenda_view.py says the same names to Juniper. One test holds both to the schema.
RIPE_WORDS = {"thread:support": "ready for you: two sources that do not depend on each other", "thread:contradiction": "ready for you: it speaks against something you hold",
              "thread:investigation_closed": "ready for you: its investigation is over"}
NO_SUPPORT_WORDS = {
    "started_by_prime": "from a look you asked for", "names_prime_act": "your own act explains it", "grading_unknown": "not graded yet",
    "not_independent": "its cause was found", "nothing_checked": "no act to check it against", "set_aside": "set aside",
    "accepted": "accepted as normal", "expired": "too old", "own_echo": "from this thread itself"}


@dataclass
class ProcessInputs:
    """What was read for one thought. ``*_error``: that read failed, and why."""

    agenda: Optional[PrimeAgendaV1] = None
    agenda_error: Optional[str] = None
    findings_error: Optional[str] = None            # orion-explorer's findings were not read the last time
    findings_read: bool = True                      # they were read at least once since orion-mind started
    woke_thread: Optional[str] = None               # the thread that started this thought
    warm: Optional[Sequence[str]] = None            # refs of the working context, warmest first
    warm_error: Optional[str] = None
    labels: Mapping[str, str] = field(default_factory=dict)   # ref -> words, only for a ref that opened now
    wordless: Collection[str] = ()                  # the refs in ``labels`` that hold only the name of their kind
    labels_error: Optional[str] = None
    looks: Optional[Sequence[Mapping[str, Any]]] = None       # exploration_work rows: in line, running, or ended since the last thought
    looks_error: Optional[str] = None
    census: Optional[Mapping[str, Any]] = None      # orion-prediction GET /scouts/census
    census_error: Optional[str] = None
    regions: Optional[Sequence[Mapping[str, Any]]] = None     # GET /scouts/regions
    regions_error: Optional[str] = None
    body: Optional[Sequence[Mapping[str, Any]]] = None        # one row a sensor series of the last 7 days
    body_error: Optional[str] = None


@dataclass
class Shown:
    threads: set[str] = field(default_factory=set)
    items: set[str] = field(default_factory=set)
    refs: set[str] = field(default_factory=set)
    requests: set[str] = field(default_factory=set)
    work: set[str] = field(default_factory=set)         # investigations and reviews, by request_id
    at: Optional[datetime] = None


def _cut(text: Any, cap: int = LABEL_SHOWN) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= cap else text[:cap - 3] + "..."


def _age(now: datetime, at: datetime) -> str:
    hours = max(0.0, (now - at).total_seconds()) / 3600
    return f"{hours * 60:.0f} min" if hours < 2 else f"{hours:.0f} h" if hours < 48 else f"{hours / 24:.0f} days"


def _count(n: int, one: str, many: Optional[str] = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def _words_of(ref: str, inputs: ProcessInputs, cap: int = 90) -> str:
    """A ref to copy, with its words when it opened."""
    words = _cut(inputs.labels.get(ref), cap) if cap else ""
    return f"{words} [{ref}]" if words else f"[{ref}]"


def _warm_lines(inputs: ProcessInputs, shown: Shown) -> list[str]:
    if inputs.warm is None:
        return [f"WARM NOW: could not be read ({inputs.warm_error or 'not read'})"]
    if not inputs.warm:
        return ["WARM NOW: nothing"]
    if inputs.labels_error:
        return [f"WARM NOW: {_count(len(inputs.warm), 'thing')} in the working context, and they could not be opened ({inputs.labels_error})"]
    opened = [r for r in inputs.warm if r in inputs.labels]
    shown.refs.update(opened[:WARM_SHOWN])
    words = ", ".join(_words_of(r, inputs) for r in opened[:WARM_SHOWN]) or "nothing that could be opened"
    gone = len(inputs.warm) - len(opened)
    return [f"WARM NOW: {words}" + (f" ({gone} more could not be opened here)" if gone else "")]


def _found(row: Mapping[str, Any]) -> str:
    n = row.get("found")
    return "what it found was not stored" if n is None else f"found {n}" if n else "found nothing"


def _look_lines(inputs: ProcessInputs, now: datetime, shown: Shown) -> list[str]:
    asked = list(inputs.agenda.looks) if inputs.agenda else []
    mine = {k.work_id: k.request_id for k in asked if k.work_id}
    under, next_, ended = [], [], []    # (goes first, line, the ref it shows, the request_id it shows)
    rows = inputs.looks or []
    for row in rows:
        ref, rid = str(row["start_ref"]), mine.get(row["work_id"])
        # by_direction: an answer to a thread named something to look at first, and this is the look that came of it.
        steered = bool(row.get("by_direction"))
        start, whose = _words_of(ref, inputs), (f", the look you asked for (request_id {rid})" if rid else
                                                ", opened because an answer said to look somewhere first" if steered else "")
        if row["state"] == "running":
            under.append((bool(rid) or steered, f"  {row['domain']} explorer: from {start}, step {row['steps'] + 1} of {row['steps_max'] or '?'}{whose}", ref, rid))
        elif row["state"] in ("requested", "admitted"):
            next_.append((bool(rid) or steered, f"  {row['domain']} explorer: {start}{whose}", ref, rid))
        elif row["state"] != "refused":
            how = _found(row) if row["state"] == "done" else f"{row['state']}: {_cut(row['reason'], 90)}"
            ended.append((bool(row.get("found")) or bool(rid) or steered, f"  {row['domain']} explorer: from {start}. {how}{whose}", ref, rid))
    # A look orion-explorer has not taken yet has no row there.
    for k in asked:
        start = _words_of(k.start_ref, inputs)
        if k.state == "asked" or (k.state == "admitted" and k.work_id not in {r["work_id"] for r in rows}):
            next_.append((True, f"  the look you asked for (request_id {k.request_id}): from {start}, "
                          + ("no explorer has taken it yet" if k.state == "asked" else "taken by an explorer"), k.start_ref, k.request_id))
        elif k.state in ("refused", "expired") and k.ended_at and now - k.ended_at < timedelta(hours=24):
            ended.append((True, f"  the look you asked for from {start} was {k.state}: {_cut(k.reason, 120)}", k.start_ref, None))

    def part(title: str, found: list[tuple[bool, str, str, Optional[str]]], none: str) -> list[str]:
        found = sorted(found, key=lambda x: not x[0])
        # With no row read, what is listed comes from the agenda alone: the look Prime asked for.
        printed = found[:LOOKS_SHOWN]
        shown.refs |= {ref for _, _, ref, _ in printed}
        shown.requests |= {rid for _, _, _, rid in printed if rid}
        head = title if inputs.looks is not None else f"{title}: could not be read ({inputs.looks_error or 'not read'})"
        more = len(found) - len(printed)
        return [head, *([x[1] for x in printed] or ([f"  {none}"] if inputs.looks is not None else [])), *([f"  ({more} more)"] if more > 0 else [])]

    refused = sum(r["state"] == "refused" for r in rows)
    empty = sum(r["state"] == "done" and r.get("found") == 0 for r in rows)
    over = sum(r["state"] not in ("running", "requested", "admitted", "refused") for r in rows)
    tally = f" ({_count(over, 'look')} ended, {empty} of them found nothing; {_count(refused, 'request was', 'requests were')} turned away)" if rows else ""
    return [*part("UNDER WAY", under, "no look is running at this moment"),
            *part("SINCE YOUR LAST THOUGHT" + tally, ended, "no look ended"), *part("NEXT", next_, "no look is in line")]


def _unanswered(t: AgendaThreadV1, items: Mapping[str, AgendaItemV1]) -> list[AgendaItemV1]:
    return [items[x] for x in t.item_ids if x in items and items[x].kind == "finding" and items[x].state == "open"]


def refs_to_open(agenda: PrimeAgendaV1, woke: Optional[str] = None) -> list[str]:
    """What the threads that will be shown are about and what their findings name, so that the lines can say it in words."""
    items = {i.item_id: i for i in agenda.items}
    out: list[str] = []
    for t in threads_to_show(agenda)[:THREADS_SHOWN]:
        out += t.core_refs[:REFS_SHOWN]
        for i in (items[x] for x in t.item_ids if x in items and items[x].kind == "finding" and (items[x].state == "open" or items[x].outcome == "kept")):
            out += [*i.refs, *named_in(i.label)]
    out += [r for w in work_to_show(agenda, woke) for r in _work_refs(w)]
    return list(dict.fromkeys(out))


def work_to_show(agenda: PrimeAgendaV1, woke: Optional[str] = None) -> list[AgendaWorkV1]:
    """What no thought has been shown the end of: on the thread that started this one (``woke``), then investigations, the longest wait first; then what is under way; then the newest answers on threads that are still open."""
    live = {t.thread_id for t in agenda.threads if t.state != "closed"}
    new = sorted((w for w in agenda.work if w.state not in WORK_OPEN and w.seen_at is None),
                 key=lambda w: (w.thread_id != woke, w.ask != "investigate", w.ended_at))
    under = [w for w in agenda.work if w.state in WORK_OPEN]
    old = sorted((w for w in agenda.work if w.state == "done" and w.seen_at is not None and w.thread_id in live), key=lambda w: w.ended_at, reverse=True)
    return [*new, *under, *old][:WORK_SHOWN]


def _work_refs(w: AgendaWorkV1) -> list[str]:
    return [*w.refs_for[:WORK_REFS], *w.refs_against[:WORK_REFS]] if w.state == "done" else []


def _work_lines(inputs: ProcessInputs, shown: Shown) -> list[str]:
    """The investigations and reviews Prime asked for. No line at all while there is none."""
    show = work_to_show(inputs.agenda, inputs.woke_thread) if inputs.agenda else []
    lines = ["WHAT YOU ASKED ABOUT A THREAD"] if show else []
    for w in show:
        shown.work.add(w.request_id)
        shown.refs.update(_work_refs(w))
        what = "investigation" if w.ask == "investigate" else "a replicant's review"
        head = f"  {what} of thread_id {w.thread_id}, {_cut(w.question)!r}: "
        if w.state in WORK_OPEN:
            lines.append(head + ("under way" + (f", it waits: {_cut(w.waits_for, 120)}" if w.waits_for else "") if w.state == "running" else
                                 "asked, no run has answered for it yet"))
            continue
        if w.state != "done":
            lines.append(head + f"{w.state}: {_cut(w.reason)}")
            continue
        new = w.seen_at is None
        lines.append(head + (f"{str(w.outcome).replace('_', ' ')}. It says: " if w.ask == "investigate" else f"it says {w.outcome}: ") + _cut(w.words, 300 if new else 140)
                     + ("" if new else " (you have seen this)"))
        if refs := w.refs_for[:WORK_REFS]:
            lines.append(f"    rests on: {', '.join(_words_of(r, inputs, 60) for r in refs)}")
        if refs := w.refs_against[:WORK_REFS]:
            lines.append(f"    speaks against it: {', '.join(_words_of(r, inputs, 60) for r in refs)}")
        if new and w.would_be_false_if:
            lines.append(f"    it looked for what would make it false: {_cut(w.would_be_false_if)}")
        if new and w.still_open:
            lines.append(f"    still open: {_cut('; '.join(w.still_open), 240)}")
        if new and w.curiosity_question:
            lines.append(f"    a question it offers for your curiosity: {_cut(w.curiosity_question)}")
    return lines


def _thread_line(t: AgendaThreadV1, items: Mapping[str, AgendaItemV1], now: datetime, shown: Shown, inputs: ProcessInputs,
                 sizes: tuple[int, int, int]) -> list[str]:
    woke, (finding_max, words_max, about_max) = inputs.woke_thread, sizes
    shown.threads.add(t.thread_id)
    how = RIPE_WORDS.get(t.ripe_reason or "", "ready for you") if t.state == "ripe" else \
        f"you saw it {_age(now, t.taken_up_at)} ago, nothing new" if t.taken_up_at else "forming"
    how += ", and it started this thought" if t.thread_id == woke else ""
    why: dict[str, int] = {}
    for s in t.supports:
        if s.no_support:
            why[NO_SUPPORT_WORDS[s.no_support]] = why.get(NO_SUPPORT_WORDS[s.no_support], 0) + 1
    beside = "; not counted: " + ", ".join(f"{n} {w}" for w, n in why.items()) if why else ""
    core = [r for r in t.core_refs][:REFS_SHOWN]
    # What made it ripe is printed before newer findings: a thought takes up the whole thread, so this is the one time it is told.
    against = {s.finding_id for s in t.supports if s.kind == "contradiction" and not s.seen and s.no_support is None and s.bears_on}
    new = {s.finding_id for s in t.supports if not s.seen and s.no_support is None}
    echo = {s.finding_id for s in t.supports if s.no_support == "own_echo"}
    shown.refs.update(core)
    mine = sorted((items[x] for x in t.item_ids if x in items and items[x].kind == "finding"
                   and (items[x].state == "open" or items[x].outcome == "kept")), key=lambda i: (i.finding_id in against, i.finding_id in new, i.n), reverse=True)
    lines = [f"- thread_id {t.thread_id} ({how}), open {_age(now, t.opened_at)}. Support: {t.support_count}{beside}. About {', '.join(_words_of(r, inputs, about_max) for r in core)}"]
    labels = {r: _cut(w, words_max) for r, w in inputs.labels.items() if r not in inputs.wordless}     # without words, ``say`` gives the id too
    for i in mine[:ITEMS_SHOWN]:
        shown.items.add(i.item_id)
        marks = [w for w, on in (("a region that changed, it can be accepted", i.region_id is not None), ("kept", i.outcome == "kept"),
                                 ("this thread's own echo, not a second source", i.finding_id in echo),
                                 (f"you said {i.direction.action}" if i.direction and i.direction.by == "prime" else
                                  f"Juniper said {i.direction.action}" if i.direction else "", i.direction is not None and i.outcome != "kept")) if on]
        lines.append(f"    item_id {i.item_id}: {_cut(say(i.label, i.refs, labels), finding_max)}" + (f" ({'; '.join(marks)})" if marks else ""))
    if len(mine) > ITEMS_SHOWN:
        lines.append(f"    ({len(mine) - ITEMS_SHOWN} older ones are not shown)")
    return lines


def threads_to_show(agenda: PrimeAgendaV1) -> list[AgendaThreadV1]:
    """The ripe ones, the longest wait first; then the newest."""
    ripe = ripe_threads(agenda)
    rest = sorted((t for t in agenda.threads if t.state in ("forming", "taken_up")),
                  key=lambda t: (t.state == "forming", t.support_count, t.as_of), reverse=True)
    return [*ripe, *rest]


def _thread_lines(inputs: ProcessInputs, now: datetime, shown: Shown, sizes: tuple[int, int, int] = THREAD_SIZES[0]) -> list[str]:
    a = inputs.agenda
    if a is None:
        return [f"THREADS FORMING: your agenda could not be read ({inputs.agenda_error or 'not read'}), so no thread can be answered now"]
    items = {i.item_id: i for i in a.items}
    live = threads_to_show(a)
    lines = ["THREADS FORMING"]
    if inputs.findings_error:
        lines.append(f"  (the explorers' newest findings could not be read: {_cut(inputs.findings_error, 120)})")
    for t in live[:THREADS_SHOWN]:
        lines += _thread_line(t, items, now, shown, inputs, sizes)
    known = inputs.findings_error is None or inputs.findings_read
    if not live:
        lines.append("  no thread is open" + ("" if inputs.findings_error is None else " in what was read before" if known else " that is known of"))
    if len(live) > THREADS_SHOWN:
        lines.append(f"  ({len(live) - THREADS_SHOWN} more threads, none of them ready, are not shown)" if len(ripe_threads(a)) <= THREADS_SHOWN
                     else f"  ({len(live) - THREADS_SHOWN} more threads are not shown, {len(ripe_threads(a)) - THREADS_SHOWN} of them ready)")
    waiting = sum(len(_unanswered(t, items)) for t in live)
    ready = len(ripe_threads(a))
    none = "nothing" if inputs.findings_error is None else "nothing that is known of, and the newest findings were not read"
    return [*lines, "WAITING ON YOU: " + (f"{_count(waiting, 'finding')} with no answer yet, {_count(ready, 'thread')} ready" if waiting or ready else none)]


def _mesh_lines(inputs: ProcessInputs, now: datetime) -> list[str]:
    organ = (inputs.census or {}).get("organ")
    if not isinstance(organ, Mapping) or not isinstance(organ.get("counts"), Mapping):
        line = f"MESH: could not be read ({inputs.census_error or 'the count is not in the answer'})"
    else:
        counts = ", ".join(f"{n} {str(k).replace('_', ' ')}" for k, n in sorted(organ["counts"].items(), key=lambda kv: -kv[1]))
        unread = ", ".join(str(r) for r in organ.get("unavailable") or [])
        line = (f"MESH: {organ.get('looked_at')} of {organ.get('regions')} regions checked in {WINDOW_HOURS} h. {counts or 'none was checked'}"
                + (f" (could not be read: {_cut(unread)})" if unread else "")
                + (f". The list of regions itself could not be read ({_cut(inputs.census.get('regions_unread'), 80)})" if inputs.census.get("regions_unread") else ""))
    if inputs.regions is None:
        return [line, f"  which regions stay changed could not be read ({inputs.regions_error or 'not read'})"]
    long = []
    for r in inputs.regions:
        look = r.get("last_look") or {}
        try:
            since = datetime.fromisoformat(str(look["changed_since"]).replace("Z", "+00:00")) if look.get("status") == "changed" else None
        except (KeyError, ValueError):
            since = None
        if since and now - since > LONG_CHANGED:
            long.append((since, f"{r.get('region_id')} for {_age(now, since)}"))
    names = [x for _, x in sorted(long)]
    return [line, *([f"  changed for more than a day: {', '.join(names[:REGIONS_SHOWN])}" + (f" and {len(names) - REGIONS_SHOWN} more" if len(names) > REGIONS_SHOWN else "")]
                    if names else [])]


def _body_line(inputs: ProcessInputs) -> str:
    from orion.prime.hunger import SURPRISE_BAR_FLOOR

    if inputs.body is None:
        return f"BODY: could not be read ({inputs.body_error or 'not read'})"
    if not inputs.body:
        return "BODY: no sensor series has been forecast in 7 days"
    missing = [str(r["series_id"]) for r in inputs.body if not r["rows"]]
    unscored = sum(bool(r["rows"]) and r["nats"] is None for r in inputs.body)
    surprising = [str(r["series_id"]) for r in inputs.body if r["rows"] and r["nats"] is not None and r["nats"] >= SURPRISE_BAR_FLOOR]
    calm = len(inputs.body) - len(missing) - len(surprising) - unscored
    return (f"BODY: {_count(len(inputs.body), 'sensor series', 'sensor series')} in {WINDOW_HOURS} h. {calm} calm, {len(surprising)} surprising"
            + (f" ({_cut(', '.join(surprising))})" if surprising else "") + f", {len(missing)} missing" + (f" ({_cut(', '.join(missing))})" if missing else "")
            + (f", {unscored} with no figure" if unscored else ""))


def process_lines(inputs: ProcessInputs, now: datetime) -> tuple[list[str], Shown]:
    shown = Shown(at=now)
    before, after = [*_warm_lines(inputs, shown), *_look_lines(inputs, now, shown), *_work_lines(inputs, shown)], [*_mesh_lines(inputs, now), _body_line(inputs)]
    for sizes in THREAD_SIZES:
        lines = [*before, *_thread_lines(inputs, now, shown, sizes), *after]
        if len("\n".join([HEADER, *lines])) <= SECTION_MAX:
            break
    # A look Prime asked for is answered by its request_id. The rules ask for its row.
    shown.items |= {i.item_id for i in (inputs.agenda.items if inputs.agenda else []) if i.kind == "request" and i.request_id in shown.requests}
    return lines, shown


__all__ = ["HEADER", "ITEMS_SHOWN", "LOOKS_SHOWN", "ProcessInputs", "Shown", "THREADS_SHOWN", "WARM_SHOWN", "WINDOW_HOURS", "process_lines", "refs_to_open",
           "threads_to_show", "work_to_show"]
