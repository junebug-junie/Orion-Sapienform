"""`dig with-you`: Hub writes the pin; dig reads the rows. A missing grant names the GRANT."""
from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping, Optional

logger = logging.getLogger("orion.dig.with_you")

from orion.wants.story import open_try

GRANT = "scripts/sql/2026-12-31_grant_orion_readonly_with_you.sql"
HINT = "services/orion-sql-db/manual_migration_orion_with_you_v1.sql, then " + GRANT
DEFAULT_HUB_URL = "http://host.docker.internal:8080"
HUB_URL_ENV = "ORION_DIG_HUB_URL"
TURN_ID_ENV = "ORION_TURN_CORRELATION_ID"
ACTOR = "orion.with_you"
ACT_VERB = "infer"

PostFn = Callable[[str, Mapping[str, Any]], tuple[int, dict[str, Any]]]


class WithYouError(ValueError):
    pass


def _default_post(url: str, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    data = json.dumps(dict(body)).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            detail = {"detail": str(exc)}
        return exc.code, detail
    except Exception as exc:  # noqa: BLE001
        return 0, {"detail": f"unknown: {type(exc).__name__}"}


def _rows(runner, sql: str) -> list[dict[str, Any]]:
    try:
        if hasattr(runner, "run"):
            out, code = runner.run(sql, ["-q", "-At"])
            if code != 0:
                raise RuntimeError(out or f"psql exit {code}")
            rows = []
            for ln in str(out).splitlines():
                ln = ln.strip()
                if ln.startswith("{"):
                    rows.append(json.loads(ln))
            return rows
        return list(runner(sql))
    except WithYouError:
        raise
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        if "permission denied" in msg or "does not exist" in msg:
            raise WithYouError(
                f"{msg} (the with-you tables or their read grant are not in place yet: {HINT}; "
                f"2026-12-31_grant_orion_readonly_with_you)"
            ) from exc
        raise WithYouError(msg) from exc


def _ask_sql(ask_id: Optional[str] = None, *, waiting: bool = False) -> str:
    where = "TRUE"
    if ask_id:
        where = f"ask_id = '{ask_id.replace(chr(39), '')}'"
    elif waiting:
        where = "status = 'waiting'"
    return (
        "SELECT row_to_json(t) FROM (SELECT ask_id, words, why_juniper, source_kind, source_ref, want_id, "
        "try_event_id, opened_corr, status, reply_text, reply_at, pin_held, pin_clock_at, pin_lost_at, "
        f"pin_stale_at, decision_reason, opened_at, answered_at FROM orion_with_you WHERE {where} "
        "ORDER BY opened_at, ask_id) t"
    )


def _want_events_sql(want_id: str) -> str:
    safe = want_id.replace("'", "")
    return (
        "SELECT row_to_json(t) FROM (SELECT event_id, action, status, at, stored_at, expect "
        f"FROM orion_want_event WHERE want_id = '{safe}') t"
    )


def _parse_open(args: list[str]) -> dict[str, str]:
    flags: dict[str, str] = {}
    words: list[str] = []
    i = 0
    while i < len(args):
        if args[i] in ("--why", "--source", "--want") and i + 1 < len(args):
            flags[args[i]] = args[i + 1]
            i += 2
            continue
        words.append(args[i])
        i += 1
    source = flags.get("--source") or ""
    if ":" not in source:
        raise WithYouError('usage: with-you open <words> --why <why> --source want:<id>|project:<id>|chat:<corr>|other:<ref>')
    kind, ref = source.split(":", 1)
    if kind not in ("want", "project", "chat", "other"):
        raise WithYouError("source kind is want, project, chat or other")
    if not ref.strip():
        raise WithYouError("a source names the record after the colon")
    want_id = (flags.get("--want") or "").strip()
    if kind == "want" and not want_id:
        want_id = ref.strip()
    return {"words": " ".join(words).strip(), "why": (flags.get("--why") or "").strip(),
            "source_kind": kind, "source_ref": f"{kind}:{ref}", "want_id": want_id}


def _standing_noes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[tuple, dict[str, Any]] = {}
    closed = [r for r in rows if r.get("status") != "waiting"]
    closed.sort(key=lambda r: (str(r.get("answered_at") or r.get("opened_at") or ""), str(r.get("ask_id") or "")))
    for row in closed:
        if row.get("want_id"):
            key: tuple = ("want", row["want_id"])
        else:
            key = (row.get("source_kind"), row.get("source_ref"))
        latest[key] = row
    return [r for r in latest.values() if r.get("status") in ("no", "no_because")]


def _want_events_for(runner, row: dict[str, Any], given: Optional[list] = None) -> Optional[list]:
    if given is not None:
        return given
    if not row.get("try_event_id") or not row.get("want_id"):
        return []
    try:
        return _rows(runner, _want_events_sql(str(row["want_id"])))
    except WithYouError:
        return None


def _print_ask(row: dict[str, Any], want_events: Optional[list] = None) -> list[str]:
    lines = [
        f"{row.get('ask_id')}: {row.get('words')}",
        f"why: {row.get('why_juniper')}",
        f"source: {row.get('source_kind')} {row.get('source_ref')}",
        f"status: {row.get('status')}",
    ]
    if row.get("want_id"):
        lines.append(f"want {row['want_id']}")
    if row.get("try_event_id"):
        if want_events is None:
            lines.append(f"try {row['try_event_id']}: the try could not be read")
        else:
            tried = open_try(want_events)
            named = str(row.get("try_event_id"))
            if tried and str(tried.get("event_id")) == named:
                lines.append(f"try {named} is open")
            elif tried:
                lines.append(f"try {named}: a newer try took its place")
            else:
                lines.append(f"try {named} was answered")
    if row.get("pin_held"):
        lines.append("pin held")
    if row.get("pin_lost_at"):
        lines.append(f"pin lost {row['pin_lost_at']}")
    if row.get("pin_stale_at"):
        lines.append(f"pin stale {row['pin_stale_at']}")
    if row.get("reply_text"):
        lines.append(f"reply: {row['reply_text']}")
    if row.get("decision_reason"):
        lines.append(f"reason: {row['decision_reason']}")
    return lines


def _file_act(ask_id: str, turn_id: str) -> None:
    try:
        from orion.dig.look import ACT_SOURCE_SERVICE
        from orion.grammar.acts import act_closed_event, act_opened_event, build_act
        from orion.grammar.output_used_families import act_signal_for

        filed = build_act(
            actor=ACTOR, verb=ACT_VERB, key=ask_id,
            **act_signal_for(ACT_VERB, ACTOR, horizon_sec=60.0,
                             basis="artifact_produced = the with-you ask was stored by Hub"),
            object_ref=f"with-you:{ask_id}", test_before=f"orion_with_you:{ask_id}",
        )
        from datetime import datetime, timezone
        common = {"source_service": ACT_SOURCE_SERVICE, "source_component": "dig.with_you",
                  "session_id": turn_id, "at": datetime.now(timezone.utc)}
        opened = act_opened_event(filed, **common)
        closed = act_closed_event(filed, produced=True, ran=False, note=f"stored, in turn {turn_id}", **common)
        from orion.dig.wants import _publish_bus
        _publish_bus(opened)
        _publish_bus(closed)
    except Exception:
        logger.warning("with_you_act_not_filed ask_id=%s turn=%s", ask_id, turn_id, exc_info=True)


def run_with_you(
    args: list[str],
    runner,
    post: Optional[PostFn] = None,
    environ: Optional[Mapping[str, str]] = None,
    want_events: Optional[list] = None,
) -> tuple[list[str], dict[str, Any]]:
    env = environ if environ is not None else os.environ
    post = post or _default_post
    if not args:
        raise WithYouError("usage: with-you list | with-you <id> | with-you open|reply|withdraw ...")
    verb = args[0]
    if verb == "open":
        parsed = _parse_open(args[1:])
        if not parsed["words"] or not parsed["why"]:
            raise WithYouError('usage: with-you open <words> --why <why> --source <kind:ref>')
        turn_id = str(env.get(TURN_ID_ENV) or "").strip()
        if not turn_id:
            raise WithYouError(f"refused outside a turn (no {TURN_ID_ENV})")
        hub = str(env.get(HUB_URL_ENV) or DEFAULT_HUB_URL).rstrip("/")
        body = {
            "turn_id": turn_id, "words": parsed["words"], "why_juniper": parsed["why"],
            "source_kind": parsed["source_kind"], "source_ref": parsed["source_ref"],
        }
        if parsed.get("want_id"):
            body["want_id"] = parsed["want_id"]
        status, payload = post(f"{hub}/api/with-you", body)
        if status != 200 or not payload.get("ok"):
            raise WithYouError(str(payload.get("detail") or status))
        ask = payload.get("ask") or {}
        _file_act(str(ask.get("ask_id") or ""), turn_id)
        noes = []
        try:
            noes = _standing_noes(_rows(runner, _ask_sql()))
        except WithYouError:
            noes = []
        lines = _print_ask(ask, _want_events_for(runner, ask, want_events))
        if noes:
            lines.append("noes that stand:")
            for row in noes:
                lines.append(f"  {row.get('ask_id')}: {row.get('status')} {row.get('decision_reason') or ''}".rstrip())
        return lines, {"ask": ask, "standing_noes": noes}
    if verb == "reply":
        if len(args) < 3:
            raise WithYouError("usage: with-you reply <id> <words>")
        turn_id = str(env.get(TURN_ID_ENV) or "").strip()
        if not turn_id:
            raise WithYouError(f"refused outside a turn (no {TURN_ID_ENV})")
        hub = str(env.get(HUB_URL_ENV) or DEFAULT_HUB_URL).rstrip("/")
        status, payload = post(f"{hub}/api/with-you/{args[1]}/reply", {"text": " ".join(args[2:])})
        if status != 200 or not payload.get("ok"):
            raise WithYouError(str(payload.get("detail") or status))
        ask = payload.get("ask") or {}
        return _print_ask(ask, _want_events_for(runner, ask, want_events)), payload
    if verb == "withdraw":
        if len(args) != 2:
            raise WithYouError("usage: with-you withdraw <id>")
        turn_id = str(env.get(TURN_ID_ENV) or "").strip()
        if not turn_id:
            raise WithYouError(f"refused outside a turn (no {TURN_ID_ENV})")
        hub = str(env.get(HUB_URL_ENV) or DEFAULT_HUB_URL).rstrip("/")
        status, payload = post(f"{hub}/api/with-you/{args[1]}/withdraw", {"turn_id": turn_id})
        if status != 200 or not payload.get("ok"):
            raise WithYouError(str(payload.get("detail") or status))
        _file_act(args[1], turn_id)
        ask = payload.get("ask") or {}
        return _print_ask(ask, _want_events_for(runner, ask, want_events)), payload
    if verb == "list":
        rows = _rows(runner, _ask_sql(waiting=True))
        if not rows:
            return ["no with-you ask is waiting"], {"asks": []}
        lines = []
        for row in rows:
            lines.extend(_print_ask(row, _want_events_for(runner, row, want_events)))
            lines.append("")
        return lines, {"asks": rows}
    ask_id = verb
    rows = _rows(runner, _ask_sql(ask_id))
    if not rows:
        raise WithYouError(f"no with-you ask {ask_id}")
    row = rows[0]
    events = want_events
    if events is None and row.get("want_id"):
        try:
            events = _rows(runner, _want_events_sql(str(row["want_id"])))
        except WithYouError:
            events = None
    return _print_ask(row, events), {"ask": row}
