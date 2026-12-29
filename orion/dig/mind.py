"""``dig mind-now`` and ``dig thread <id>``: what Orion's own processes are doing, and one thread of Prime's work agenda (issue #5158, D8).

Sources: orion-mind over HTTP (``/presence``, ``/agenda``; it alone holds the live agenda), and Postgres through ReadOnlyPsql for the looks, the
evidence of a finding and the words of a record. The words about threads are orion/prime/agenda_view.py, the same the Hub panel shows.

Each source that cannot be read says so on its own line. A missing thread is called missing only when every place it could be was read.
Exploration work and looks are read from the views in ``orion_scope``. What says how a look was picked (mode, why, asked_by, picked_by, reach) is
never asked for: a comparison of those is running, and Orion is not shown it before it ends.
"""

from __future__ import annotations

import csv
import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Optional

from orion.exploration.rules import UNTESTED
from orion.prime import agenda_view as av
from orion.schemas.agenda import PrimeAgendaV1

MIND_URL_ENV = "ORION_DIG_MIND_URL"
DEFAULT_MIND_URL = "http://orion-athena-mind:6611"     # its port on the container network; the host publishes it only to itself
HTTP_TIMEOUT_SEC = 8.0
THREAD_ID = re.compile(r"(?:thread:)?([A-Za-z0-9_-]{1,80})")
EVIDENCE_SHOWN = 4
THREADS_SHOWN = 8
LOOKS_SHOWN = 5
OFF = "the agenda is off"   # how orion-mind's 404 starts when PRIME_EXPLORER_URL is empty
LINE = 260
csv.field_size_limit(10_000_000)

WORK_SQL = """SELECT kind, state, count(*) AS n,
       to_char(max(coalesce(finished_at, started_at, requested_at)) AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS last
  FROM orion_scope.exploration_work
 WHERE requested_at > now() - interval '24 hours' OR state IN ('requested', 'admitted', 'running') GROUP BY kind, state ORDER BY kind, n DESC"""
NOW_SQL = """SELECT kind, domain, start_ref, state, waiting_on FROM orion_scope.exploration_work
 WHERE state IN ('requested', 'admitted', 'running') ORDER BY requested_at DESC LIMIT 5"""
# What was left unlooked on purpose and is unlooked still (issue #6025, orion/exploration/rules.py UNTESTED). No 24 h limit: a look that never
# happened does not age. A graph look that opened the start later takes it off.
UNLOOKED_SQL = f"""SELECT start_ref, reason, count(*) OVER () AS n, to_char(requested_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS at
  FROM (SELECT DISTINCT ON (start_ref) start_ref, reason, requested_at FROM orion_scope.exploration_work
         WHERE state = 'refused' AND starts_with(reason, '{UNTESTED}') ORDER BY start_ref, requested_at DESC) u
 WHERE NOT EXISTS (SELECT 1 FROM orion_scope.exploration_work o WHERE o.start_ref = u.start_ref AND o.domain = 'graph'
                     AND o.requested_at > u.requested_at AND (o.state = 'done' OR o.start_ref = ANY(o.opened_refs)))
 ORDER BY requested_at DESC LIMIT 3"""
SENTINEL_SQL = """SELECT status, count(*) AS n, count(DISTINCT region_id) AS regions,
       to_char(max(read_at) AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS last
  FROM orion_scope.scout_look WHERE forecast_at > now() - interval '24 hours' GROUP BY status ORDER BY n DESC"""

Get = Callable[[str], Any]
Rows = Callable[[str], list[Mapping[str, str]]]


class MindError(Exception):
    pass


class AgendaOff(MindError):
    pass


def mind_url() -> str:
    return (os.environ.get(MIND_URL_ENV) or DEFAULT_MIND_URL).rstrip("/")


def _get(path: str) -> Any:
    with urllib.request.urlopen(mind_url() + path, timeout=HTTP_TIMEOUT_SEC) as resp:  # noqa: S310 -- internal service URL
        return json.loads(resp.read())


def ask_mind(path: str, get: Optional[Get] = None) -> dict[str, Any]:
    """The reply, or MindError with why there is none."""
    try:
        said = (get or _get)(path)
    except urllib.error.HTTPError as exc:
        try:
            why = str(json.loads(exc.read()).get("detail") or "")
        except (ValueError, AttributeError, OSError):
            why = ""
        if why.startswith(OFF):
            raise AgendaOff(why) from exc
        if why == "Not Found":
            why = "this version of orion-mind has no agenda yet"
        raise MindError(f"orion-mind: {why or f'HTTP {exc.code}'}") from exc
    except Exception as exc:  # noqa: BLE001 -- unreachable is unread, never "nothing there"
        raise MindError(f"orion-mind did not answer: {type(exc).__name__}") from exc
    if not isinstance(said, dict):
        raise MindError("orion-mind gave a reply dig does not understand")
    return said


def ask_agenda(get: Optional[Get] = None) -> tuple[PrimeAgendaV1, dict[str, Any]]:
    said = ask_mind("/agenda", get)
    try:
        for key in ("wakes", "wakes_used_24h", "wakes_budget", "findings_read_at", "findings_error", "regions_read"):
            said[key]
        return PrimeAgendaV1.model_validate(said["agenda"]), said
    except (KeyError, ValueError) as exc:
        raise MindError(f"orion-mind sent an agenda dig does not understand ({type(exc).__name__})") from exc


def _words(refs: Iterable[str], rows: Rows, unread: list[str]) -> dict[str, str]:
    refs = list(dict.fromkeys(refs))
    sql = av.words_sql(refs)
    if sql is None:
        return {}
    if len(refs) > av.WORDS_REFS_MAX:
        unread.append(f"the names of {len(refs) - av.WORDS_REFS_MAX} records, so ids stand in for them: too many for one read")
    try:
        return av.words_of(rows(sql))
    except RuntimeError as exc:
        unread.append(f"the names of the records, so ids stand in for them: {exc}")
        return {}


def _clock(when: Any) -> str:
    """UTC, as the records have it. '' for no time."""
    if not when:
        return ""
    if not isinstance(when, datetime):
        try:
            when = datetime.fromisoformat(str(when).replace("Z", "+00:00"))
        except ValueError:
            return str(when)
    return when.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%MZ")


def _answer(a: Optional[Mapping[str, Any]]) -> str:
    if not a:
        return ""
    bits = [f"{a['by']} said: {a['said']}" + (f", because \"{a['reason']}\"" if a["reason"] else "")]
    bits += [f"look first at {', '.join(a['look_first'])}"] if a["look_first"] else []
    bits += [f"leave out {', '.join(a['leave_out'])}"] if a["leave_out"] else []
    bits += [f"only {', '.join(a['only'])} records"] if a["only"] else []
    return "; ".join(bits) + f" ({_clock(a['at'])})"


def _cut(line: str) -> str:
    return line if len(line) <= LINE else line[:LINE - 3] + "..."


def mind_now(rows: Rows, get: Optional[Get] = None) -> tuple[list[str], dict[str, Any]]:
    """(lines, everything read). MindError when nothing could be read."""
    lines: list[str] = []
    full: dict[str, Any] = {}
    unread: list[str] = []
    try:
        p = full["presence"] = ask_mind("/presence", get)
        lines.append(f"Prime: {p['presence']}, {p['activation']}, since {_clock(p['since'])} ({p['reason']})."
                     + (f" It could not read: {', '.join(map(str, p['unread']))}." if p.get("unread") else ""))
    except (MindError, KeyError) as exc:
        unread.append(f"Prime's state: {exc if isinstance(exc, MindError) else 'orion-mind sent a reply without ' + str(exc)}")
    try:
        work = full["explorers"] = rows(WORK_SQL)
        for kind in dict.fromkeys(["explorer", *(w["kind"] for w in work)]):
            mine = [w for w in work if w["kind"] == kind]
            lines.append(f"{kind.capitalize()}s, looks asked for in the last 24 h or still open: " + (", ".join(f"{w['n']} {w['state']}" for w in mine) or "none") + "."
                         + (f" Last one {_clock(max(w['last'] for w in mine))}." if mine else ""))
        now = full["explorers_now"] = rows(NOW_SQL)
        lines += [_cut(f"  now {n['state']}: {n['domain']}, from {av.plain(n['start_ref'])}" + (f", waits for {n['waiting_on'].replace('_', ' ')}" if n["waiting_on"] else "")) for n in now]
        if left := rows(UNLOOKED_SQL):
            full["left_unlooked"] = left
            lines.append(f"Left unlooked on purpose, and unlooked still: {left[0]['n']}. The newest:")
            lines += [_cut(f"  {_clock(u['at'])} {av.plain(u['start_ref'])} [{u['start_ref']}]{u['reason'].removeprefix(UNTESTED)}") for u in left]
    except RuntimeError as exc:
        unread.append(f"the explorers' looks: {exc}")
    try:
        seen = full["sentinels"] = rows(SENTINEL_SQL)
        lines.append("Sentinels, looks in the last 24 h: " + (", ".join(f"{s['n']} {s['status'] or 'not read yet'}" for s in seen) if seen else "none") + "."
                     + (f" Last one {_clock(max(s['last'] for s in seen))}." if any(s["last"] for s in seen) else ""))
    except RuntimeError as exc:
        unread.append(f"the sentinels' looks: {exc}")
    try:
        agenda, said = ask_agenda(get)
        v = full["agenda"] = av.view(agenda, _words(av.refs_of(agenda), rows, unread))
        full["agenda_read"] = {k: said[k] for k in said if k != "agenda"}
        lines.append(f"Agenda: {len(v['threads'])} open thread(s), {sum(t['ready'] for t in v['threads'])} ready. Findings started {said['wakes_used_24h']} of at most "
                     f"{said['wakes_budget']} thoughts in 24 h" + ("." if said["wakes"] else "; at the moment a ready thread starts none (switched off)."))
        if held := {"body_strained": "Prime's body is strained", "body_unknown": "Prime's body could not be read"}.get(said.get("wake_held_by") or ""):
            lines.append(f"A ready thread starts no thought at the moment: {held}.")
        if said["findings_error"]:
            unread.append(f"the newest findings ({said['findings_error']}); last read {_clock(said['findings_read_at']) or 'never since orion-mind started'}")
        elif not said["regions_read"]:
            unread.append("whether the changes the sentinels found are still there; those findings wait until it can be read")
        for k in v["looks"][:LOOKS_SHOWN]:
            lines.append(_cut(f"look Prime asked for: {k['why']} (from {k['start']}): {k['became']}" + (f", {k['reason']}" if k["reason"] else "")))
        if len(v["looks"]) > LOOKS_SHOWN:
            lines.append(f"and {len(v['looks']) - LOOKS_SHOWN} more looks in the file.")
        for w in v.get("work", [])[:LOOKS_SHOWN]:
            why = w["reason"] or w["waits_for"]
            lines.append(_cut(f"{w['kind']} Prime asked for: {w['question']}: {w['became']}" + (f", {why}" if why else "") + (f": {w['says']}" if w["says"] else "")))
        if v["refused"]:
            lines.append(f"{len(v['refused'])} answer(s) were refused; the file says why.")
        if v["dropped"]:
            lines.append("Dropped because the agenda was full: " + ", ".join(f"{d['n']} {d['what']}" for d in v["dropped"]) + ".")
        for t in v["threads"][:THREADS_SHOWN]:     # last, so that a full agenda cuts none of the lines above
            lines.append(f"thread {t['thread_id']}: {t['why']}")
            more = f" (and {len(t['findings']) - 1} more findings)" if len(t["findings"]) > 1 else ""
            lines += [_cut(f"  - {t['findings'][0]['label']}") + more] if t["findings"] else []
        if len(v["threads"]) > THREADS_SHOWN:
            lines.append(f"and {len(v['threads']) - THREADS_SHOWN} more threads in the file.")
    except AgendaOff:
        full["agenda"] = None
        lines.append("Agenda: switched off. orion-mind has no address for the explorers (PRIME_EXPLORER_URL is empty), so it reads no findings.")
    except MindError as exc:
        unread.append(f"the agenda: {exc}")
    if not full:
        raise MindError("nothing could be read. " + "; ".join(unread))
    full["unread"] = unread
    return [f"COULD NOT READ {u}" for u in unread] + lines, full


EVIDENCE_COLUMNS = "finding_id, kind, array_to_json(things) AS things, array_to_json(evidence_refs) AS evidence_refs, upstream, measure, found_at"


def _evidence(finding_ids: list[str], rows: Rows, unread: list[str]) -> Optional[dict[str, dict[str, Any]]]:
    """finding_id -> its row. None: could not be read."""
    if not finding_ids:
        return {}
    ids = ", ".join("'" + f + "'" for f in finding_ids if re.fullmatch(r"[A-Za-z0-9_-]{1,80}", f))
    try:
        return {r["finding_id"]: {**r, "things": json.loads(r["things"]), "evidence_refs": json.loads(r["evidence_refs"])}
                for r in rows(f"SELECT {EVIDENCE_COLUMNS} FROM exploration_finding WHERE finding_id IN ({ids})")}
    except (RuntimeError, ValueError, KeyError) as exc:
        unread.append(f"the evidence: {exc}")
        return None


def _evidence_lines(found: Optional[dict[str, dict[str, Any]]], finding_id: str, words: Mapping[str, str]) -> list[str]:
    if found is None:
        return []
    if finding_id.startswith("miss-"):  # a guess of Orion's that went wrong (orion/expecting/unexplained.py): no explorer found it
        return [f"    evidence: expectation_result:{finding_id.removeprefix('miss-')}"]
    if finding_id not in found:
        return ["    evidence: the finding's own record is not there"]
    refs = found[finding_id]["evidence_refs"]
    lines = [_cut(f"    evidence: {r}" + (f" {av.plain(r, words)}" if words.get(r) else "")) for r in refs[:EVIDENCE_SHOWN]]
    return lines + ([f"    evidence: and {len(refs) - EVIDENCE_SHOWN} more in the file"] if len(refs) > EVIDENCE_SHOWN else [])


def thread(thread_id: str, rows: Rows, get: Optional[Get] = None) -> tuple[list[str], dict[str, Any]]:
    """One thread: from the live agenda, or else from the items orion-durable-runs stored."""
    m = THREAD_ID.fullmatch(thread_id)
    if m is None:
        raise MindError(f"not a thread id: {thread_id[:80]!r}. `mind-now` lists them")
    tid, unread, live = m.group(1), [], None
    try:
        agenda, _ = ask_agenda(get)
        live = next((t for t in agenda.threads if t.thread_id == tid), None)
    except MindError as exc:
        unread.append(f"the live agenda: {exc}")
    if live is None:
        return _stored(tid, rows, unread)
    items = {i.item_id: i for i in agenda.items}
    finding_ids = [items[i].finding_id for i in live.item_ids if i in items and items[i].finding_id]
    found = _evidence(finding_ids, rows, unread)
    words = _words([*av.refs_of(agenda, tid), *(r for f in (found or {}).values() for r in f["evidence_refs"])], rows, unread)
    t = av.thread_view(live, items, words)
    lines = [f"thread {tid}: {t['why']}",
             f"Opened {_clock(t['opened_at'])}. " + (f"Prime last saw it {_clock(t['seen_by_prime_at'])}." if t["seen_by_prime_at"] else "Prime has not seen it yet."),
             f"About: {', '.join(a['words'] for a in t['about']) or 'nothing named'}. {t['support_count']} separate source(s)."]
    for f in t["findings"]:
        counts = f"does not count: {f['not_counted']}" if f["not_counted"] else f"source {f['source']}" if f["source"] else "not weighed"
        if f["same_source_as"]:
            counts += f", shared with {len(f['same_source_as'])} other(s) here, so they count once"
        lines.append(_cut(f"- {f['label']} [finding:{f['finding_id']}] ({counts})"))
        lines.append(_cut("    " + (_answer(f["answer"]) or (f"{f['ended']['how']}" if f["ended"] else "no answer yet"))))
        lines += _evidence_lines(found, f["finding_id"], words)
    refused = [r for r in agenda.refused if r.answer.thread_id == tid]
    lines += [_cut(f"refused: {r.answer.by.capitalize()}, {av.ANSWERED[r.answer.action]}: {r.why}") for r in refused]
    return [f"COULD NOT READ {u}" for u in unread] + lines, {
        "thread": t, "evidence": found, "refused": [r.model_dump(mode="json") for r in refused], "unread": unread}


def _stored(tid: str, rows: Rows, unread: list[str]) -> tuple[list[str], dict[str, Any]]:
    try:
        items = rows("SELECT finding_id, regexp_replace(label, '[[:space:]]+', ' ', 'g') AS label, state, outcome, opened_at, closed_at, direction, prime_answer FROM prime_agenda_item "
                     f"WHERE thread_id = '{tid}' AND kind = 'finding' ORDER BY opened_at")
    except RuntimeError as exc:
        where = f"COULD NOT READ {unread[0]}" if unread else "it is not on the live agenda"
        raise MindError(f"{where}. The stored items could not be read either: {exc}. This does not say that there is no such thread") from exc
    if not items:
        if unread:
            raise MindError(f"no stored item has thread {tid}, but COULD NOT READ {unread[0]}. It may be there.")
        raise MindError(f"no thread {tid}: not on the live agenda, and no stored item has it. A joined thread goes on under the other one's id")
    found = _evidence([i["finding_id"] for i in items if i["finding_id"]], rows, unread)
    words = _words([r for i in items for r in av.named_in(i["label"])] + [r for f in (found or {}).values() for r in f["evidence_refs"]], rows, unread)
    lines = [f"thread {tid}, from the stored items" + (" (the live agenda could not be read)." if unread and unread[0].startswith("the live agenda") else ": it is no longer on the live agenda."),
             "Which findings shared a source is not stored."]
    for i in items:
        lines.append(_cut(f"- {av.say(i['label'], [], words)} [finding:{i['finding_id']}]"))
        end = f"{av.OUTCOME.get(i['outcome'], i['outcome'])} {_clock(i['closed_at'])}" if i["state"] != "open" else "open when it was last stored"
        try:
            d = json.loads(i["direction"]) if i["direction"] else None
            said = f"{str(d['by']).capitalize()} said: {av.ANSWERED[d['action']]}" + (f", because \"{d['reason']}\"" if d.get("reason") else "") if d else "no answer"
        except (ValueError, KeyError, TypeError):
            said = "its answer is stored in a form dig does not understand"
        late = "; its work had closed before any answer" if i["prime_answer"] == "none_before_close" else ""
        lines.append(_cut(f"    {end}; {said}{late}"))
        lines += _evidence_lines(found, i["finding_id"], words)
    return [f"COULD NOT READ {u}" for u in unread] + lines, {"stored_items": items, "evidence": found, "unread": unread}
