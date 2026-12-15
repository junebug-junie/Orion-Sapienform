#!/usr/bin/env python3
"""Read-only: who wrote the continuity thread on recent Hub turns (Epic 4 self-echo).

For each Hub chat turn in harness_turn_trace it prints Orion's share of the PCR continuity
thread: Orion chars / (Orion + Juniper chars). When recall stamped the turn (after the Epic 4
deploy) it reads the stamp from the jsonb path run_artifact.recall_debug.continuity_authorship
(the harness-governor copy; recall_debug.pcr.continuity_authorship as a fallback), never by text
match on draft_text / final_text, which holds Orion's own prose.
For older turns it rebuilds the split from the stored digest text, and takes each line's
author from the chat_history_log row the line came from (prompt / response / client_meta),
never from the label in front of the text. Authorship rule:
services/orion-recall/app/continuity_authorship.py.

Usage:
  python3 scripts/measure_continuity_self_echo.py --since 2026-12-01T03:40 [--until ...] [--json] [--strict]

Exit codes with --strict: 0 pass, 1 acceptance failed. A window where no turn had a continuity
block is "nothing to judge": acceptance.verdict is nothing_to_judge, a NOTE goes to stderr, and the
exit is 0, so a quiet night does not train anyone to ignore exit 1 (Orion r3 on PR #4741, q3).
Without --strict the exit is always 0.

The acceptance block also prints stamped_turns, turns_flagged_stamp_missing and the count of
harness-governor log lines "continuity_authorship_missing" in the same window (docker logs; the
value is "unavailable" where docker cannot be read, e.g. inside Orion's container).

Belief lane (issue #4743): belief_* numbers read the chat lines of the belief digest. After the
orion-recall deploy with #4743, belief_unknown_chars should read ~0 (every kept half carries an
author label) and belief_stamp_* come from recall_telemetry.belief_authorship (joined on corr_id):
belief_turns_bound_fired says how often Orion's share was capped, and
belief_turns_rendered_over_allowance (the allowance re-checked on what rendered) should be 0. belief_stamp_column reads "unavailable" until that column exists. The belief numbers
are reported, not part of the acceptance verdict (which is about the continuity thread).

For acceptance after a deploy, --since must be after the deploy: older turns carry no stamp (or an
older stamp without bound_enabled) and fail the acceptance block by design.

Read-only. When ORION_READONLY_PG_DSN (root .env_example) or else ORION_CURIOSITY_PG_DSN (Orion's
container) is set, it runs over TCP where docker exec is not allowed; it refuses any role but
orion_readonly and any database but conjourney, and runs the same query checks inside a READ ONLY
transaction. Otherwise every query goes through scripts/orion_sql_read.py: Orion's own read role
(orion_readonly), one SELECT, inside a READ ONLY transaction. Keep-up runs and Orion can run it
(or rerun the same SQL) with the same eyes. Run it after the recall / cortex-exec /
harness-governor deploy to confirm the stamp, and whenever the share needs a fresh read.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SQL_READ = [sys.executable, str(Path(__file__).resolve().parent / "orion_sql_read.py")]
FENCE = re.compile(r"```.*?```", re.DOTALL)  # closed fences only, as in continuity_authorship
PAIR = re.compile(r'^ExactUserText: "(.*?)"\s*OrionResponse: "(.*)$', re.DOTALL)
USER_ONLY = re.compile(r'^(?:Older_user_turn|ExactUserText): "(.*?)"?$', re.DOTALL)
# Chat sources whose lines carry author tags from the row's columns (worker._sql_chat,
# storage/falkor_chat_adapter.py, the entity injector). Every other source's line is unknown.
TAGGED_SOURCES = {"sql_chat", "falkor_chat"}
# Belief-digest chat sources: the same set recall's belief stamp counts
# (services/orion-recall/app/belief_authorship.CHAT_SOURCES), so belief_unknown_chars here and the
# stamp's unknown_chars cover the same lines (Orion r1 q4 on PR #4786).
BELIEF_CHAT_SOURCES = {"sql_chat", "falkor_chat", "rdf_chat"}
# Optional TCP path (Orion r1 on PR #4741, q3): Orion's container cannot docker exec, so a DSN for the
# orion_readonly role runs the same checked query over TCP. Never a wider role: refused unless
# current_user is orion_readonly. The DSN holds a password: set it in the environment, never commit it.
# Existing keys only (Orion r2 on PR #4741, q1): ORION_READONLY_PG_DSN is the root .env_example key the
# analysis scripts use; Orion's container carries ORION_CURIOSITY_PG_DSN, which connects as orion_readonly.
DSN_ENVS = ("ORION_READONLY_PG_DSN", "ORION_CURIOSITY_PG_DSN")
READ_ROLE = "orion_readonly"
READ_DATABASE = "conjourney"
LABELLED = re.compile(r"^(Orion(?: \([^)]*\))?|[^:]{1,48} \(in the room, not Orion\)): (.*)$", re.DOTALL)


def _check(sql: str) -> str:
    """The same query checks scripts/orion_sql_read.py applies (one read statement)."""
    spec = importlib.util.spec_from_file_location("orion_sql_read", SQL_READ[1])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check(sql)


def _q_dsn(sql: str, dsn: str) -> Any:
    try:
        import psycopg  # type: ignore

        connect = psycopg.connect
    except ImportError:  # pragma: no cover - depends on the host
        import psycopg2  # type: ignore

        connect = psycopg2.connect
    query = _check(sql)  # refused before any connection is made
    conn = connect(dsn)
    try:
        # Autocommit so BEGIN READ ONLY below is the transaction's first statement (an implicit
        # transaction opened by an earlier SELECT could no longer be switched to read only).
        conn.autocommit = True
        cur = conn.cursor()
        cur.execute("BEGIN READ ONLY")
        cur.execute("SET LOCAL statement_timeout = '60s'")
        cur.execute("select current_user, current_database()")
        role, database = cur.fetchone()
        if role != READ_ROLE:
            raise SystemExit(f"refused: the DSN connects as {role!r}; only {READ_ROLE} is allowed")
        if database != READ_DATABASE:
            raise SystemExit(f"refused: the DSN opens database {database!r}; only {READ_DATABASE} is allowed")
        cur.execute(query)
        row = cur.fetchone()
        value = row[0] if row else None
        return json.loads(value) if isinstance(value, str) else value
    finally:
        try:
            conn.cursor().execute("ROLLBACK")
        finally:
            conn.close()


def _dsn() -> str:
    for key in DSN_ENVS:
        value = os.environ.get(key, "").strip()
        if value and "CHANGE_ME" not in value:
            return value
    return ""


def _q(sql: str) -> Any:
    dsn = _dsn()
    if dsn:
        return _q_dsn(sql, dsn)
    out = subprocess.run([*SQL_READ, sql], check=True, capture_output=True, text=True).stdout.strip()
    return json.loads(out) if out else None


# Reply labels in the belief digest. Before issue #4743: "OrionResponse:". After: the labels
# services/orion-recall/app/belief_authorship.py renders (reply_label): "Orion (earlier, <date>):",
# "Orion (reached out unprompted, <date>):", "<name> (in the room, not Orion, <date>):".
# Anchored at the line start or after the user half's closing quote, so a prompt that quotes a
# digest is not split inside Juniper's words. "Orion (in AI Town, ...)" counts with the peers: it is
# an AI Town row, outside Orion's chat share (as the continuity rule counts AI Town rows). "... "
# before the label is the pre-#4743 window cut, which opened right at the label.
BELIEF_ORION_LABEL = re.compile(r'(?:^|(?<=" )|(?<=\.\.\. ))(?:OrionResponse:|Orion \((?:earlier|reached out unprompted)[^)]*\):)\s*')
BELIEF_PEER_LABEL = re.compile(r'(?:^|(?<=" ))(?:[^":]{1,48} \(in the room, not Orion[^)]*\)|Orion \(in AI Town[^)]*\)):\s*')
# A reply no row metadata attributes (rdf_chat): counted as unknown, never as Orion's.
BELIEF_UNKNOWN_LABEL = re.compile(r'(?:^|(?<=" ))Reply \(author unknown[^)]*\):\s*')


def _belief(digest: str) -> dict:
    """Chat turns inside the belief digest, reported apart from the continuity share. Text after an
    Orion reply label is Orion's, after a peer label the peer's, text after "ExactUserText:" (and
    before a reply label) is the user's. A line with no label at all is unknown: before issue
    #4743 the window cut often removed both labels ("... text ..."); after it, every kept half
    carries its label, so belief_unknown_chars should read ~0."""
    c = {"belief_chat_lines": 0, "belief_user_chars": 0, "belief_orion_reply_chars": 0, "belief_peer_chars": 0,
         "belief_unknown_chars": 0, "belief_orion_earlier_labels": 0}
    for line in (digest or "").split("\n"):
        if not line.startswith("- [") or "] " not in line:
            continue
        source = line[3:].split(":", 1)[0].split("]", 1)[0]
        if source not in BELIEF_CHAT_SOURCES:
            continue
        body = line.split("] ", 1)[1]
        c["belief_chat_lines"] += 1
        reply = BELIEF_ORION_LABEL.search(body)
        reply_key = "belief_orion_reply_chars"
        for other, key in ((BELIEF_PEER_LABEL.search(body), "belief_peer_chars"),
                           (BELIEF_UNKNOWN_LABEL.search(body), "belief_unknown_chars")):
            if other and (not reply or other.start() < reply.start()):
                reply, reply_key = other, key
        before, after = (body[: reply.start()], body[reply.end():]) if reply else (body, "")
        if reply:
            c[reply_key] += len(after.strip().strip('"'))
            if reply.group(0).startswith("Orion ("):
                c["belief_orion_earlier_labels"] += 1
        user_part = before.partition("ExactUserText:")
        if user_part[1]:
            c["belief_user_chars"] += len(user_part[2].strip().strip('"'))
        elif not reply:
            c["belief_unknown_chars"] += len(body)
        elif before.strip():
            # "... tail of the user's words" OrionResponse: ...: the head was cut by the window.
            c["belief_user_chars"] += len(before.strip().strip('"').lstrip(".").strip())
    return c


def _belief_by_workflow(per_turn: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in per_turn:
        if not p.get("belief_chat_lines"):
            continue
        fam = str(p.get("w") or "unknown").split(":", 1)[0]
        f = out.setdefault(fam, {"turns": 0, "chat_lines": 0, "user_chars": 0, "orion_reply_chars": 0,
                                 "peer_chars": 0, "unknown_chars": 0, "stamped": 0, "bound_fired": 0})
        f["turns"] += 1
        f["chat_lines"] += p.get("belief_chat_lines", 0)
        f["user_chars"] += p.get("belief_user_chars", 0)
        f["orion_reply_chars"] += p.get("belief_orion_reply_chars", 0)
        f["peer_chars"] += p.get("belief_peer_chars", 0)
        f["unknown_chars"] += p.get("belief_unknown_chars", 0)
        f["stamped"] += 1 if p.get("belief_stamp") else 0
        f["bound_fired"] += 1 if (p.get("belief_stamp") or {}).get("bound_fired") else 0
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["unknown_chars"]))


def _belief_stamps(since: str, until: str | None) -> dict[str, dict] | None:
    """recall_telemetry.belief_authorship by corr_id (issue #4743), or None before the column exists
    (the migration is not applied yet): then the belief numbers come from the digest text only."""
    has = _q(
        "select count(*) from information_schema.columns "
        "where table_name = 'recall_telemetry' and column_name = 'belief_authorship'"
    )
    if not has:
        return None
    until_sql = f"and created_at <= '{until}'" if until else ""
    rows = _q(
        "select json_agg(json_build_object('c',corr_id,'p',profile,'s',belief_authorship) order by created_at, id) "
        f"from recall_telemetry where belief_authorship is not null and created_at >= '{since}' {until_sql}"
    ) or []
    # One allowance per (turn, profile): rows merge only within the same corr_id AND profile, so
    # chars are never judged against another profile's allowance (Orion r2 q5 on PR #4810).
    by_pair: dict[tuple[str, str], dict] = {}
    for r in rows:
        if isinstance(r.get("s"), dict):
            key = (str(r["c"]), str(r.get("p") or ""))
            by_pair[key] = _merge_belief_stamp(by_pair.get(key), r["s"])
    profiles: dict[str, list[str]] = {}
    for corr, profile in by_pair:
        profiles.setdefault(corr, []).append(profile)
    out: dict[str, dict] = {}
    for (corr, profile), stamp in by_pair.items():
        if len(profiles[corr]) == 1:
            out[corr] = stamp
        else:
            # A turn with two belief profiles is reported per profile, never merged across them.
            out[f"{corr}{PROFILE_SEP}{profile}"] = {**stamp, "profile": profile}
    return out


# Key separator for a turn that ran more than one belief profile: "<corr_id>#<profile>".
PROFILE_SEP = "#"


def _stamp_corr(key: str) -> str:
    return str(key).split(PROFILE_SEP, 1)[0]


_CORR_ID_RE = re.compile(r"[A-Za-z0-9_:.\-]{1,128}")


def _corr_ids_with_trace(corr_ids: list[str]) -> set[str]:
    """The corr_ids that have a harness_turn_trace row in any workflow (Orion r3 q3 on PR #4786).
    A belief stamp whose corr_id is not here is a gap: counted, never silently dropped. Ids that
    are not plain tokens are left out of the query and so count as gaps."""
    ids = sorted({c for c in corr_ids if _CORR_ID_RE.fullmatch(c)})
    if not ids:
        return set()
    found = _q(
        "select json_agg(distinct correlation_id) from harness_turn_trace where correlation_id in ("
        + ",".join(f"'{c}'" for c in ids) + ")"
    ) or []
    return {str(c) for c in found if isinstance(c, str)}


def _dist(values: list) -> dict[str, Any]:
    """n, mean, p50, p90 and max of a list of numbers (nearest-rank percentiles), None when empty."""
    xs = sorted(float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool))
    if not xs:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "max": None}

    def rank(p: float) -> float:
        return round(xs[min(len(xs) - 1, max(0, int(-(-p * len(xs) // 1)) - 1))], 4)

    return {"n": len(xs), "mean": round(sum(xs) / len(xs), 4), "p50": rank(0.5), "p90": rank(0.9), "max": round(xs[-1], 4)}


def _allowance_from_counts(stamps: list[dict]) -> dict[str, int]:
    """Which allowance term decided (share, floor, openings) on the stamps where the bound fired."""
    return {k: sum(1 for s in stamps if s.get("bound_fired") and s.get("allowance_from") == k)
            for k in ("share", "floor", "openings")}


# Flags that are true for a turn when any of its belief recalls set them.
BELIEF_OR_FLAGS = ("bound_fired", "bound_fired_injected", "bound_fired_recency", "bound_fired_unknown_path", "over_allowance",
                   "rendered_over_allowance", "bound_added_orion_chars")
# Settings, not counts: the latest row's value, never summed.
BELIEF_SETTING_FIELDS = ("schema", "floor_chars", "max_share", "allowance_from", "bound_enabled")
# Counts that add up across a turn's rows (chars of text, lines, ids). allowance_chars and
# rendered_allowance_chars add up on purpose: each row's digest had its own allowance, and the
# turn's total room is their sum (compare with the summed Orion chars).
BELIEF_SUM_FIELDS = ("user_chars", "quoted_chars", "orion_reply_chars", "orion_unprompted_chars", "peer_chars",
                     "npc_chars", "unknown_chars", "orion_chars_before_bound", "allowance_chars",
                     "rendered_allowance_chars", "orion_openings_chars", "orion_chars_rendered_if_bound_off",
                     "rendered_chat_lines", "chat_lines_selected", "chat_lines_not_rendered", "empty_chat_lines",
                     "labels_reattached", "orion_lines_clamped", "orion_lines_clamped_injected",
                     "orion_lines_clamped_recency", "orion_lines_clamped_unknown_path")


def _belief_stamp_census(belief_stamps: dict[str, dict] | None, traces: list[dict]) -> dict[str, Any]:
    """Every belief stamp in the window, whether or not its turn is in --workflow (Orion r3 q3 on
    PR #4786). belief_stamps_total is the acceptance figure: belief acceptance is read over all of
    them. A stamp with no harness_turn_trace row in any workflow is a gap, counted here."""
    if belief_stamps is None:
        return {}
    stamps = list(belief_stamps.values())
    in_workflow = {str(t.get("c")) for t in traces}
    keys = list(belief_stamps)
    traced = _corr_ids_with_trace(sorted({_stamp_corr(k) for k in keys if _stamp_corr(k) not in in_workflow}))
    gaps = [k for k in keys if _stamp_corr(k) not in in_workflow and _stamp_corr(k) not in traced]
    return {
        "belief_stamps_total": len(stamps),
        "belief_stamps_in_workflow": sum(1 for k in keys if _stamp_corr(k) in in_workflow),
        # Turns that ran more than one belief profile: one stamp per profile, never merged.
        "belief_turns_multi_profile": len({_stamp_corr(k) for k in keys if PROFILE_SEP in k}),
        "belief_stamps_other_workflow": sum(1 for k in keys if _stamp_corr(k) in traced),
        "belief_stamps_without_trace_row": len(gaps),
        "belief_stamps_rendered_no_chat_line": sum(1 for s in stamps if not s.get("rendered_chat_lines")),
        "belief_orion_share": _dist([s.get("orion_share") for s in stamps]),
        "belief_allowance_from": _allowance_from_counts(stamps),
        "belief_stamps_unknown_chars": sum(int(s.get("unknown_chars") or 0) for s in stamps),
        "belief_stamps_rendered_over_allowance": sum(1 for s in stamps if s.get("rendered_over_allowance")),
    }


def _share_cap(stamps: list[dict]) -> dict[str, Any]:
    """Stamps whose orion_share is above max_share, and which allowance term decided on every stamp
    (not only where the bound fired): share, floor or openings (Orion r2 q1 on PR #4810)."""
    over = [s for s in stamps if s.get("orion_share") is not None and s.get("max_share") is not None
            and s["orion_share"] > s["max_share"]]
    return {
        "stamps": len(stamps),
        "over_max_share": len(over),
        "decided_by": {k: sum(1 for s in stamps if s.get("allowance_from") == k) for k in ("share", "floor", "openings")},
        "over_max_share_decided_by": {k: sum(1 for s in over if s.get("allowance_from") == k)
                                      for k in ("share", "floor", "openings")},
    }


def _merge_belief_stamp(acc: dict | None, stamp: dict) -> dict:
    """Multi-recall turns only (none in the 7 days to 2026-12-09; a single-row turn passes through
    unchanged). One turn can run the belief recall more than once (Orion r2 on PR #4786): one stamp per
    corr_id, summing the *_chars and line counts and OR-ing the flags, in row order (created_at,
    id). stamp_rows says how many rows were merged. Other fields keep the latest row's value."""
    if acc is None:
        return {**stamp, "stamp_rows": 1}
    out = dict(acc)
    for key, value in stamp.items():
        if key in BELIEF_OR_FLAGS:
            # None means "not judged" (bound off); it stays None only when every row says None.
            prev = acc.get(key)
            out[key] = None if prev is None and value is None else (bool(prev) or bool(value))
        elif key in BELIEF_SUM_FIELDS and isinstance(value, (int, float)) and not isinstance(value, bool):
            out[key] = (acc.get(key) or 0) + value
        elif key.endswith("_ids") and isinstance(value, list):
            seen = list(acc.get(key) or [])
            out[key] = seen + [v for v in value if v not in seen]
        else:
            out[key] = value  # settings and anything new: the latest row's value
    # Shares from the summed chars, so they agree with the counts (undefined with no user words).
    orion = (out.get("orion_reply_chars") or 0) + (out.get("orion_unprompted_chars") or 0)
    user = out.get("user_chars") or 0
    out["orion_share"] = round(orion / (orion + user), 4) if user else None
    before = out.get("orion_chars_before_bound")
    if isinstance(before, (int, float)):
        out["orion_share_before_bound"] = round(before / (before + user), 4) if user else None
    out["stamp_rows"] = int(acc.get("stamp_rows") or 1) + 1
    return out


def _norm(s: str) -> str:
    return " ".join(str(s or "").split()).lower()


def _resp_author(row: dict | None) -> str:
    if row is None:
        return "unknown"
    meta = row.get("m") or {}
    # Same rule as the live path (continuity_authorship.row_line_author): a peer only when
    # external_responder is an object that names a participant (Orion r2 q6).
    resp = meta.get("external_responder") if isinstance(meta, dict) else None
    if isinstance(resp, dict) and (resp.get("participant_kind") or resp.get("participant_id")):
        return "peer"
    if isinstance(meta, dict) and str(meta.get("unsolicited")).lower() == "true":
        return "orion_unprompted"
    return "orion_reply"


def _rebuild(digest: str, rows: list[dict]) -> dict:
    c = {"user": 0, "quoted": 0, "orion_reply": 0, "orion_unprompted": 0, "peer": 0, "unknown": 0, "leaked_pairs": 0,
         "unknown_source_lines": 0}
    by_prompt = [(r, _norm(r.get("p"))) for r in rows if r.get("p")]
    by_resp = [(r, _norm(r.get("r"))) for r in rows if r.get("r")]

    def find(text: str, index: list) -> dict | None:
        key = _norm(text)[:60]
        return next((r for r, n in index if key and n.startswith(key)), None)

    def add_user(text: str) -> None:
        q = sum(len(m.group(0)) for m in FENCE.finditer(text))
        c["quoted"] += q
        c["user"] += len(text) - q

    block = None
    for line in (digest or "").split("\n"):
        if line.startswith("[Lived memories"):
            block = "lived"
            continue
        if line.startswith("[Recent thread"):
            block = "thread"
            continue
        if block != "thread" or not line.startswith("- ["):
            continue
        body = line.split("] ", 1)[1] if "] " in line else ""
        source = line[3:].split(":", 1)[0].split("]", 1)[0]
        if source not in TAGGED_SOURCES:
            # A line from a source the authorship rule does not tag (falkor_chat until 2026-12-08)
            # counts as unknown, never as Juniper or Orion, so a second source cannot hide.
            c["unknown"] += len(body)
            c["unknown_source_lines"] += 1
            continue
        m = PAIR.match(body)
        if m:
            c["leaked_pairs"] += 1
            add_user(m.group(1))
            row = find(m.group(1), by_prompt) if m.group(1) else find(m.group(2), by_resp)
            author = ("peer" if row and (row.get("m") or {}).get("external_responder") else "orion_reply") if m.group(1) else _resp_author(row)
            c[author] += len(m.group(2).rstrip('"'))
            continue
        m = USER_ONLY.match(body)
        if m:
            add_user(m.group(1))
            continue
        m = LABELLED.match(body)
        if m:
            c[_resp_author(find(m.group(2), by_resp))] += len(m.group(2))
            continue
        c["unknown"] += len(body)
    orion = c["orion_reply"] + c["orion_unprompted"]
    # Same rule as continuity_authorship.measure: undefined with no Juniper words (Orion r3 q3).
    c["orion_share"] = round(orion / (orion + c["user"]), 4) if c["user"] else None
    c["outreach_only"] = bool(orion) and not c["user"]
    return c


GOVERNOR_CONTAINER = "orion-athena-harness-governor"
GOVERNOR_WARNINGS = ("continuity_authorship_missing", "continuity_without_pcr")


def _docker_ts(value: str) -> str:
    """docker logs accepts Z or +00:00, not +0000: always UTC with Z (naive input is UTC, as hosts run UTC)."""
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _governor_started_at(container: str) -> str | None:
    """When the governor container started (UTC, naive ISO), or None when docker cannot say.
    docker logs holds only the current container's lines, so a restart inside the window cuts the
    log count short; the acceptance block then compares turns from this moment on (issue #4792)."""
    try:
        out = subprocess.run(["docker", "inspect", "-f", "{{.State.StartedAt}}", container],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    raw = (out.stdout or "").strip()
    if out.returncode != 0 or not raw:
        return None
    m = re.match(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(\.\d+)?(Z|[+-]\d{2}:\d{2})?$", raw)
    if not m:
        return None
    dt = datetime.fromisoformat(m.group(1) + (m.group(2) or "")[:7] + ("+00:00" if m.group(3) in (None, "Z") else m.group(3)))
    return dt.astimezone(timezone.utc).replace(tzinfo=None).isoformat()


def _naive_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return dt.astimezone(timezone.utc).replace(tzinfo=None) if dt.tzinfo is not None else dt


def _governor_warning_lines(since: str, until: str | None, container: str) -> dict[str, Any]:
    """Count governor warning lines in the window from docker logs, or "unavailable"."""
    cmd = ["docker", "logs", "--since", _docker_ts(since)]
    if until:
        cmd += ["--until", _docker_ts(until)]
    try:
        out = subprocess.run(cmd + [container], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return {k: "unavailable" for k in GOVERNOR_WARNINGS}
    if out.returncode != 0:
        return {k: "unavailable" for k in GOVERNOR_WARNINGS}
    text = (out.stdout or "") + (out.stderr or "")  # docker logs splits the app's stderr out (2>&1)
    return {k: sum(1 for line in text.splitlines() if k in line) for k in GOVERNOR_WARNINGS}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--since", required=True, help="UTC timestamp, e.g. 2026-12-01T03:40")
    ap.add_argument("--until", default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 when acceptance fails (for cron or keep-up runs); nothing to judge exits 0")
    ap.add_argument("--governor-container", default=GOVERNOR_CONTAINER,
                    help="harness-governor container whose log is counted for missing-stamp warnings")
    ap.add_argument("--workflow", default="chat",
                    help="harness_turn_trace.workflow to read (default chat, Juniper's Hub turns); "
                         "a prefix ending in % matches many, e.g. 'session_roundup%%'; '%%' reads every workflow")
    args = ap.parse_args()
    if not args.workflow or not re.fullmatch(r"[A-Za-z0-9_:\-]*%?", args.workflow):
        raise SystemExit("refused: --workflow takes letters, digits, _ : - and an optional trailing %")
    for value in (args.since, args.until):
        if value is not None:
            datetime.fromisoformat(value)  # refuses anything that is not a timestamp
    until = f"and created_at <= '{args.until}'" if args.until else ""
    traces = _q(
        "select json_agg(json_build_object('c',correlation_id,'t',created_at,"
        "'w',workflow,'cd',run_artifact->'recall_debug'->>'continuity_digest',"
        "'bd',run_artifact->'recall_debug'->>'belief_digest',"
        "'missing',run_artifact->'recall_debug'->'continuity_authorship_missing',"
        "'nopcr',run_artifact->'recall_debug'->'continuity_without_pcr',"
        "'stamp',coalesce(run_artifact->'recall_debug'->'continuity_authorship',"
        "run_artifact->'recall_debug'->'pcr'->'continuity_authorship')) order by created_at) "
        f"from harness_turn_trace where workflow {'like' if args.workflow.endswith('%') else '='} "
        f"'{args.workflow}' and created_at >= '{args.since}' {until}"
    ) or []
    rows = _q(
        "select json_agg(json_build_object('p',prompt,'r',response,'m',client_meta)) from chat_history_log "
        f"where created_at >= timestamp '{args.since}' - interval '1 day'"
    ) or []
    belief_stamps = _belief_stamps(args.since, args.until)
    per_turn = []
    for t in traces:
        stamp = t.get("stamp")
        belief = _belief(t.get("bd") or "")
        bs = (belief_stamps or {}).get(str(t["c"]))
        by_profile = {
            k.split(PROFILE_SEP, 1)[1]: v for k, v in (belief_stamps or {}).items()
            if PROFILE_SEP in k and _stamp_corr(k) == str(t["c"])
        }
        if by_profile:
            belief["belief_stamps_by_profile"] = by_profile
        if isinstance(bs, dict):
            belief["belief_stamp"] = bs
        if isinstance(stamp, dict):
            # "missing": the governor also flags a stamped turn whose block was not measured.
            per_turn.append({"corr": t["c"], "at": t["t"], "w": t.get("w"), "from": "stamp", **stamp, **belief,
                             "missing": bool(t.get("missing"))})
        else:
            per_turn.append({"corr": t["c"], "at": t["t"], "w": t.get("w"), "from": "rebuilt", **_rebuild(t.get("cd") or "", rows),
                             **belief, "missing": bool(t.get("missing")), "nopcr": bool(t.get("nopcr"))})
    keys = ("user", "quoted", "orion_reply", "orion_unprompted", "peer", "unknown")
    tot = {k: sum(int(p.get(k, p.get(f"{k}_chars", 0)) or 0) for p in per_turn) for k in keys}
    orion = tot["orion_reply"] + tot["orion_unprompted"]
    shares = [p["orion_share"] for p in per_turn if p.get("orion_share") is not None]
    # A block is the digest text. Stamps before issue #4792 came only with a chat thread, so a
    # stamp without block_holds still counts as a block; a newer stamp on an empty render does not.
    with_block = sum(
        1 for p, t in zip(per_turn, traces)
        if (t.get("cd") or "").strip() or (p["from"] == "stamp" and "block_holds" not in p)
    )
    stamped = [p for p in per_turn if p["from"] == "stamp"]
    summary = {
        "turns": len(per_turn),
        # Read these three first: a 0 below means nothing to judge, never a pass (Orion r3 q1).
        "turns_with_continuity_block": with_block,
        "turns_without_continuity_block": len(per_turn) - with_block,
        "stamped_turns": len(stamped),
        # What the stamped blocks held (stamp block_holds, issue #4792): a chat thread, lived
        # memories only (consult turns, PR round-ups), or nothing. Older stamps lack the field.
        "stamped_turns_chat_thread": sum(1 for p in stamped if "chat_thread" in (p.get("block_holds") or [])),
        "stamped_turns_lived_only": sum(1 for p in stamped if p.get("block_holds") == ["lived_memories"]),
        "stamped_turns_empty_block": sum(1 for p in stamped if p.get("block_holds") == []),
        # Stamped, but nobody measured the text (counted as unstamped in acceptance).
        "stamped_turns_not_measured": sum(1 for p in stamped if "not_measured" in (p.get("block_holds") or [])),
        "turns_with_thread": len(shares),
        "turns_no_thread": len(per_turn) - len(shares),
        # Juniper had no words in the thread: share is undefined, not a failure (Orion r3 q3).
        "turns_outreach_only": sum(1 for p in per_turn if p.get("outreach_only")),
        # Acceptance: Orion's chars against the allowance the bound computed, not share vs
        # max_share; the per-line openings can legitimately put share above max_share (r3 q2).
        "stamped_turns_over_allowance": sum(1 for p in stamped if p.get("over_allowance")),
        "stamped_turns_share_over_max": sum(
            1 for p in stamped
            if p.get("orion_share") is not None and p.get("max_share") is not None and p["orion_share"] > p["max_share"]
        ),
        "stamped_allowance_from": _allowance_from_counts(stamped),
        # The live share, not the config value: the floor or the openings can decide, so
        # max_share alone says little about what rendered (Orion r3 q2 on PR #4786).
        "continuity_orion_share": _dist([p.get("orion_share") for p in stamped]),
        "turns_share_zero": sum(1 for s in shares if s == 0),
        "turns_share_over_half": sum(1 for s in shares if s > 0.5),
        "orion_share_chars": round(orion / (orion + tot["user"]), 4) if orion + tot["user"] else None,
        "share_if_replies_removed": round(tot["orion_unprompted"] / (tot["orion_unprompted"] + tot["user"]), 4)
        if tot["orion_unprompted"] + tot["user"] else None,
        "turns_with_leaked_pairs": sum(1 for p in per_turn if p.get("leaked_pairs")),
        # Lines no author rule covers: rebuilt turns count lines from untagged sources, stamped
        # turns count the stamp's unknown_lines. Any non-zero value needs a look.
        "turns_with_unknown_lines": sum(
            1 for p in per_turn
            if p.get("unknown_source_lines") or p.get("unknown_lines") or p.get("unknown_chars")
            or (p["from"] == "rebuilt" and p.get("unknown"))
        ),
        "turns_bound_fired": sum(1 for p in per_turn if p.get("bound_fired")),
        # Unknown chars sit outside the share. Upper bound if every unknown char were Orion's, so
        # untagged text cannot lower the reported share unseen (Orion r1 on PR #4741, q8).
        "orion_share_if_unknown_is_orion": round(
            (orion + tot["unknown"]) / (orion + tot["unknown"] + tot["user"]), 4
        ) if orion + tot["unknown"] + tot["user"] else None,
        # The governor flags a turn whose continuity thread arrived with no stamp.
        "turns_flagged_stamp_missing": sum(1 for p in per_turn if p.get("missing")),
        # A continuity thread from a path with no bound at all (no pcr_ran; governor flag).
        "turns_flagged_continuity_without_pcr": sum(1 for p in per_turn if p.get("nopcr")),
        # Same turn id selected twice in one thread (stamp's duplicate_turn_ids; Orion r3 q1).
        # Rebuilt (pre-stamp) turns carry no ids, so they are not counted here.
        "stamped_turns_with_duplicate_turn_ids": sum(1 for p in stamped if (p.get("duplicate_turn_ids") or 0) > 0),
        # Belief lane, reported apart: chat turns (mostly FalkorDB entity-injected) inside belief_digest.
        "belief_turns_with_chat_lines": sum(1 for p in per_turn if p.get("belief_chat_lines")),
        "belief_user_chars": sum(p.get("belief_user_chars", 0) for p in per_turn),
        "belief_orion_reply_chars": sum(p.get("belief_orion_reply_chars", 0) for p in per_turn),
        "belief_unknown_chars": sum(p.get("belief_unknown_chars", 0) for p in per_turn),
        "belief_peer_chars": sum(p.get("belief_peer_chars", 0) for p in per_turn),
        # Lines whose reply carries the post-#4743 label (Orion's earlier words, with a date).
        "belief_orion_earlier_labels": sum(p.get("belief_orion_earlier_labels", 0) for p in per_turn),
        # The live stamp (recall_telemetry.belief_authorship, joined on corr_id). "unavailable"
        # until the column exists (migration not applied, so recall has not deployed with #4743).
        "belief_stamp_column": "present" if belief_stamps is not None else "unavailable",
        "belief_stamped_turns": sum(1 for p in per_turn if p.get("belief_stamp")),
        "belief_turns_bound_fired": sum(1 for p in per_turn if (p.get("belief_stamp") or {}).get("bound_fired")),
        # Which path the cap landed on (stamp bound_fired_injected / _recency, Orion r2 on PR #4786).
        "belief_turns_bound_fired_injected": sum(
            1 for p in per_turn if (p.get("belief_stamp") or {}).get("bound_fired_injected")
        ),
        "belief_turns_bound_fired_recency": sum(
            1 for p in per_turn if (p.get("belief_stamp") or {}).get("bound_fired_recency")
        ),
        # A cut line with no path tag: a route nobody tagged (never counted as recency). Should be 0.
        "belief_turns_bound_fired_unknown_path": sum(
            1 for p in per_turn if (p.get("belief_stamp") or {}).get("bound_fired_unknown_path")
        ),
        # Turns where the capped digest rendered more Orion chars than the uncapped one would have
        # at the same budget (shorter replies let another Orion line fit). Should be 0.
        "belief_turns_bound_added_orion_chars": sum(
            1 for p in per_turn if (p.get("belief_stamp") or {}).get("bound_added_orion_chars")
        ),
        # Multi-recall turns only: a turn that ran the belief recall more than once, so its stamp
        # merged several recall_telemetry rows. Read 0 on every turn of the 7 days to 2026-12-09
        # (Orion r1 q7 on PR #4810); kept so the merge rule shows the day it starts to apply.
        "belief_turns_multi_recall": sum(
            1 for p in per_turn if int((p.get("belief_stamp") or {}).get("stamp_rows") or 1) > 1
        ),
        "belief_turns_over_allowance": sum(
            1 for p in per_turn if (p.get("belief_stamp") or {}).get("over_allowance")
        ),
        # The cap makes over_allowance 0 by construction; this one re-checks on the lines that
        # rendered after the budget cut (a digest left Orion-heavy by the cut). Should be 0.
        "belief_turns_rendered_over_allowance": sum(
            1 for p in per_turn if (p.get("belief_stamp") or {}).get("rendered_over_allowance")
        ),
        "belief_stamp_orion_chars_before_bound": sum(
            int((p.get("belief_stamp") or {}).get("orion_chars_before_bound") or 0) for p in per_turn
        ),
        "belief_stamp_orion_chars_after_bound": sum(
            int((p.get("belief_stamp") or {}).get("orion_reply_chars") or 0)
            + int((p.get("belief_stamp") or {}).get("orion_unprompted_chars") or 0)
            for p in per_turn
        ),
        "belief_stamp_chat_lines_not_rendered": sum(
            int((p.get("belief_stamp") or {}).get("chat_lines_not_rendered") or 0) for p in per_turn
        ),
        "belief_stamp_empty_chat_lines": sum(
            int((p.get("belief_stamp") or {}).get("empty_chat_lines") or 0) for p in per_turn
        ),
        "belief_stamp_unknown_chars": sum(
            int((p.get("belief_stamp") or {}).get("unknown_chars") or 0) for p in per_turn
        ),
        # Per workflow family (the part before ":"), so a loop where Orion writes unprompted
        # (endogenous_outreach, curiosity_*, reminiscence_*) is read on its own (Orion r1 q1).
        # Run with --workflow '%' to read every workflow.
        "belief_by_workflow": _belief_by_workflow(per_turn),
        **_belief_stamp_census(belief_stamps, traces),
        "belief_stamp_labels_reattached": sum(
            int((p.get("belief_stamp") or {}).get("labels_reattached") or 0) for p in per_turn
        ),
        **{f"{k}_chars": v for k, v in tot.items()},
    }
    # Acceptance (Orion r2 on PR #4741, q3). A measure_only stamp (bound off) or a removed leak is a fail.
    reasons = []
    if not with_block:
        reasons.append("no turn had a continuity block: nothing to judge")
    # A no-PCR thread owes no stamp (no bound ran); it has its own reason below, not this one.
    nopcr = sum(1 for p in per_turn if p.get("nopcr"))
    owed = with_block - nopcr
    # Counted per turn, never as len(stamped) < owed: since issue #4792 an empty render is stamped
    # too, and a stamp on a turn with no block must not cancel a block turn that has none.
    # A stamp whose block_holds says not_measured counts as no stamp: recall stamped the block but
    # nobody measured who wrote its text (Orion r1 q2 on PR #4810).
    unstamped = sum(
        1 for p, t in zip(per_turn, traces)
        if (t.get("cd") or "").strip() and not p.get("nopcr")
        and (p["from"] != "stamp" or "not_measured" in (p.get("block_holds") or []))
    )
    if unstamped:
        reasons.append(f"{unstamped} turns with a continuity block carried no stamp")
    # The digest text shows a chat thread but the stamp does not name one (Orion r1 q3 on PR #4810):
    # a label that exists is not a label that is right (issue #4806's shape). Only stamps with
    # block_holds (after issue #4792) are judged; older stamps came only with a thread.
    text_label_disagree = sum(
        1 for p, t in zip(per_turn, traces)
        if p["from"] == "stamp" and "block_holds" in p
        and "not_measured" not in (p.get("block_holds") or [])
        and (t.get("cd") or "").startswith("[Recent thread")  # the header leads; a lived line may quote it
        and "chat_thread" not in (p.get("block_holds") or [])
    )
    # And the other way (Orion r2 q4): a digest that opens with lived memories (no thread before
    # them) whose stamp claims a chat thread.
    lived_label_disagree = sum(
        1 for p, t in zip(per_turn, traces)
        if p["from"] == "stamp" and "block_holds" in p
        and (t.get("cd") or "").startswith("[Lived memories")
        and "chat_thread" in (p.get("block_holds") or [])
    )
    summary["stamped_turns_text_label_disagree"] = text_label_disagree
    summary["stamped_turns_lived_label_disagree"] = lived_label_disagree
    if text_label_disagree:
        reasons.append(f"{text_label_disagree} stamped turns whose digest shows a chat thread the stamp does not name")
    if lived_label_disagree:
        reasons.append(f"{lived_label_disagree} stamped turns whose digest opens with lived memories but the stamp claims a chat thread")
    off = sum(1 for p in stamped if not p.get("bound_enabled"))
    if off:
        reasons.append(f"{off} stamped turns ran with the bound off (measure_only)")
    # Reply text that reached a user line upstream (the bound removed it; its presence means the
    # upstream lean failed). orion_reply_chars is not used: an empty-prompt Orion row is legit.
    removed = sum(1 for p in stamped if p.get("leaked_reply_chars_removed"))
    if removed:
        reasons.append(f"{removed} stamped turns had Orion reply chars removed from a user line")
    labelled = sum(1 for p in stamped if p.get("user_lines_releaned"))
    if labelled:
        reasons.append(f"{labelled} stamped turns had a user line still carrying the pair label")
    if summary["turns_with_leaked_pairs"]:
        reasons.append(f"{summary['turns_with_leaked_pairs']} unstamped turns rendered a leaked ExactUserText/OrionResponse pair")
    if summary["stamped_turns_over_allowance"]:
        reasons.append(f"{summary['stamped_turns_over_allowance']} stamped turns over the allowance")
    if summary["turns_with_unknown_lines"]:
        reasons.append(f"{summary['turns_with_unknown_lines']} turns had lines no author rule covers")
    if summary["stamped_turns_with_duplicate_turn_ids"]:
        reasons.append(f"{summary['stamped_turns_with_duplicate_turn_ids']} stamped turns selected the same turn id twice")
    if summary["turns_flagged_continuity_without_pcr"]:
        reasons.append(f"{summary['turns_flagged_continuity_without_pcr']} turns rendered a continuity thread without PCR (no bound)")
    nothing = not with_block
    if nothing:
        reasons = [r for r in reasons if not r.startswith("no turn had a continuity block")]
    gov_lines = _governor_warning_lines(args.since, args.until, args.governor_container)
    # docker logs holds only the running container's lines. When the governor restarted inside the
    # window, compare the log with the turns flagged since that restart (issue #4792: a restart at
    # 04:01Z read as 0 log lines against 11 flagged turns).
    gov_from = _governor_started_at(args.governor_container)
    log_from = None
    if gov_from and _naive_utc(gov_from) > _naive_utc(args.since):
        log_from = gov_from
    flagged_in_log = sum(
        1 for p in per_turn if p.get("missing") and (log_from is None or _naive_utc(p["at"]) >= _naive_utc(log_from))
    )
    summary["acceptance"] = {
        "verdict": "nothing_to_judge" if nothing and not reasons else ("pass" if not reasons else "fail"),
        **({"note": "no turn had a continuity block: nothing to judge"} if nothing else {}),
        "pass": not reasons and not nothing,
        "reasons": reasons,
        # Read together (Orion r3 q2): stamps that arrived, turns the governor flagged, and the
        # governor's own warning lines for the same window. They should agree.
        "stamped_turns": summary["stamped_turns"],
        "turns_flagged_stamp_missing": summary["turns_flagged_stamp_missing"],
        "governor_log_continuity_authorship_missing": gov_lines["continuity_authorship_missing"],
        "governor_log_continuity_without_pcr": gov_lines["continuity_without_pcr"],
        # The log covers the window from here (the governor's start when it restarted after --since).
        "governor_log_covers_from": log_from or args.since,
        # Compare this one with governor_log_continuity_authorship_missing: same span, same rail.
        # The governor logs when the turn starts and writes harness_turn_trace when it ends, so a
        # turn still running shows in the log one row ahead of this count.
        "turns_flagged_stamp_missing_in_log_span": flagged_in_log,
    }
    # Belief lane, judged over every stamp in the window (belief_stamps_total), not only the turns
    # in --workflow. Reported beside the continuity verdict; --strict still reads that one only.
    if belief_stamps is not None:
        b_total = summary.get("belief_stamps_total", 0)
        b_reasons = []
        if summary.get("belief_stamps_unknown_chars"):
            b_reasons.append(f"{summary['belief_stamps_unknown_chars']} belief chars with no author")
        if summary.get("belief_stamps_rendered_over_allowance"):
            b_reasons.append(f"{summary['belief_stamps_rendered_over_allowance']} belief stamps over the allowance as rendered")
        summary["acceptance"]["belief"] = {
            "verdict": "nothing_to_judge" if not b_total else ("pass" if not b_reasons else "fail"),
            "belief_stamps_total": b_total,
            "reasons": b_reasons,
            # Stamps whose turn wrote no harness_turn_trace row (yet: a turn still running writes it
            # at its end). Shown, not failed: the stamp's own numbers are already counted above.
            "stamps_without_trace_row": summary.get("belief_stamps_without_trace_row", 0),
            "orion_share": summary.get("belief_orion_share"),
            "allowance_from": summary.get("belief_allowance_from"),
        }
    # Share cap not binding (Orion r2 q1 on PR #4810): the allowance is the largest of the share
    # term, the floor and the openings, so a thread with few or no Juniper words is decided by the
    # floor and can sit far above max_share. That is the design today (issue for the floor rule),
    # so it is a note beside the verdict, not a failure.
    # Thread stamps only: a no-thread stamp (lived-only, empty, not_measured) reads allowance_from
    # "floor" by arithmetic and would inflate the floor count. Old stamps (no block_holds) came only
    # with a thread.
    thread_stamps = [p for p in stamped if "block_holds" not in p or "chat_thread" in (p["block_holds"] or [])]
    cont_cap = _share_cap(thread_stamps)
    cont_cap["threads_user_chars_zero"] = sum(1 for p in thread_stamps if not p.get("user_chars"))
    belief_cap = _share_cap(list((belief_stamps or {}).values()))
    summary["share_cap_continuity"] = cont_cap
    summary["share_cap_belief"] = belief_cap
    notes = []
    for lane, cap in (("continuity", cont_cap), ("belief", belief_cap)):
        if cap["over_max_share"]:
            notes.append(
                f"share cap not binding ({lane}): {cap['over_max_share']} of {cap['stamps']} stamps over max_share; "
                f"allowance decided by floor {cap['decided_by']['floor']}, share {cap['decided_by']['share']}, "
                f"openings {cap['decided_by']['openings']}"
                + (f"; {cap['threads_user_chars_zero']} threads with user_chars 0" if lane == "continuity" else "")
            )
    multi = sum(1 for p in per_turn if p.get("belief_stamps_by_profile"))
    summary["belief_turns_multi_profile_excluded_from_per_turn"] = multi
    if multi:
        notes.append(f"{multi} turns ran two belief profiles: counted per profile in belief_stamps_total, "
                     "left out of the per-turn belief counts (belief_stamped_turns and the rest)")
    summary["acceptance"]["notes"] = notes
    if summary["acceptance"]["verdict"] == "nothing_to_judge":
        print("NOTE: no turn had a continuity block in this window: nothing to judge (not a pass, not a failure)",
              file=sys.stderr)
    block_stamped = sum(1 for p, t in zip(per_turn, traces) if p["from"] == "stamp" and (t.get("cd") or "").strip()
                        and "not_measured" not in (p.get("block_holds") or []))
    if owed > 0 and not block_stamped:
        summary["alarm"] = (
            f"{owed} turns had a continuity block and none carried the stamp: the stamp is not reaching "
            "harness_turn_trace (check recall's bus reply and the governor log continuity_authorship_missing)"
        )
        print(f"WARNING: {summary['alarm']}", file=sys.stderr)
    if args.json:
        print(json.dumps({"summary": summary, "turns": per_turn}, default=str, indent=2))
    else:
        print(json.dumps(summary, indent=2))
    return 1 if args.strict and summary["acceptance"]["verdict"] == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
