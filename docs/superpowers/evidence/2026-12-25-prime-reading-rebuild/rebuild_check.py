#!/usr/bin/env python3
"""Can a stored reading of Prime be rebuilt well enough to ask Prime's model again? Read-only, no model call, run by hand.

A reading is one thought of Prime's that was shown Orion's now (an ``experience_shown`` row, reader ``prime``). Prime's
model got two texts for it: the system prompt (the standing instructions) and the frame (what is so right now).

1. Is the sent prompt kept? Looks for whole frames in the stored records (Postgres), and in the raw bus log
   (orion-bus-mirror, a SQLite file on athena that keeps 24 hours), where Prime's call to the model passes by.
2. Where the sent prompt is there, rebuilds what the stored rows can give, with the live code, and compares line by line.
3. For older readings, whose sent prompt is gone, counts how many shown items still have their row.

"Well enough" was fixed before the first run: at least 95% of the frame's characters come back in identical lines, AND
the four sections that decide what Prime picks up come back whole (WHAT CHANGED, YOUR CONCERNS, YOUR LAST READING, WHAT
YOUR ORGANS LIVED). Lines are compared without their order, so nothing here says which reads were shown in random order.

Prints counts only: no prompt text, no thought, no id. Texts stay in memory and are never written.

    python3 rebuild_check.py > rebuild_check.json
"""
import collections
import hashlib
import json
import re
import sqlite3
import statistics
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "services" / "orion-durable-runs"), str(ROOT / "scripts")]
from app.temporal_self_store import CATCHUP_FLOOR_SQL, CATCHUP_GAPS_SQL, CATCHUP_ROWS_SQL, NOW_BY_ID_SQL  # noqa: E402
from orion.integration.organs import load_organs  # noqa: E402
from orion.physiology.families import load_families  # noqa: E402
from orion.prime import attention_line as al, decide, stretch, thought as th  # noqa: E402
from orion.schemas.temporal_self import CATCHUP_READER_KEY  # noqa: E402
from orion.temporal_self import catchup as cu  # noqa: E402
from orion.temporal_self.now import now_label  # noqa: E402
from replay_prime_now import _lit  # noqa: E402

DAYS = 14
MIRROR = "/mnt/postgres/bus-mirror/data/bus_mirror.sqlite"
CHANNEL = "orion:exec:request:LLMGatewayService"
NOW_HEAD, CHANGED, CONCERNS, LAST = ("WHAT YOUR ORGANS LIVED SINCE YOUR LAST THOUGHT", "WHAT CHANGED SINCE YOUR LAST THOUGHT",
                                     "YOUR CONCERNS", "YOUR LAST READING")
STRETCH, SCHEMA = "WHAT HAPPENED, IN ORDER", "YOUR ATTENTION SCHEMA"
MUST_BE_WHOLE = (CHANGED, CONCERNS, LAST, NOW_HEAD)
TRIED = ("Now", NOW_HEAD, SCHEMA, STRETCH, LAST)  # what this script rebuilds; anywhere else only the header line can match
ENOUGH = 0.95
MARGIN = timedelta(seconds=120)  # a now read's shown_at is 120 s before the clock (NOW_COMMIT_MARGIN_SEC)
# The frame's sections, in the code's own words (orion/prime/thought.py frame_sections). "Now" is the first line.
HEADS = (CHANGED, STRETCH, "WHAT IS PULLING AT YOU", CONCERNS, "WAITING FOR A SLOT", "HOW YOUR CONCERNS HAVE ENDED",
         "WHAT YOUR PROCESSES ARE DOING", LAST, "WHAT HAPPENED TO YOUR EARLIER MOVES", "WHAT YOU TOOK ON",
         "TURNS THAT HANDED BACK TO YOU", "QUESTIONS YOU ASKED THAT ARE STILL OPEN", "EVENTS WORTH EFFORT", "ATTENTION (",
         "BODY:", "ENERGY MONEY", "CURIOSITY (", SCHEMA, "WHAT YOU TOLD JUNIPER TODAY", "GAME SITTING", "A GAME SITTING",
         NOW_HEAD, "ORGANS YOU CAN SIGNAL", "WHAT YOU TEND TO CHOOSE", "ORGAN REPLIES")


def psql(sql):
    out = subprocess.run(["docker", "exec", "-i", "-u", "postgres", "orion-athena-sql-db", "psql", "-d", "conjourney", "-Atq",
                          "-v", "ON_ERROR_STOP=1"], check=True, capture_output=True, text=True,
                         input="SET default_transaction_read_only = on;\nSET statement_timeout = '280s';\n" + sql + ";\n").stdout
    return out.strip()


def rows(sql, **params):
    for k, v in params.items():
        sql = sql.replace(f"%({k})s", _lit(v))
    return json.loads(psql(f"SELECT coalesce(json_agg(t), '[]'::json) FROM ({sql}) t") or "[]")


def ts(v):
    return datetime.fromisoformat(v) if isinstance(v, str) else v


def sections(frame):
    """head -> its lines. A line that starts with a known header opens a section; "Now" holds the first line."""
    out, at = collections.OrderedDict(), "Now"
    for line in frame.split("\n"):
        head = next((h for h in HEADS if line.startswith(h)), None)
        if head and head not in out:
            at = head
        if line.strip():
            out.setdefault(at, []).append(line)
    return out


def shared(sent, built):
    """Characters of ``sent`` whose whole line is also in ``built`` (each built line used once)."""
    left = collections.Counter(built)
    n = 0
    for line in sent:
        if left[line] > 0:
            left[line] -= 1
            n += len(line)
    return n


# --------------------------------------------------------------------------- what the stored rows give back

REG = load_organs()


def now_section(ids, by_id, thought_at):
    items = []
    for i in ids:
        r = by_id.get(i)
        if r is None:
            continue
        items.append({"event_id": i, "organ": REG.organ_of.get(r["source_kind"], "?"),
                      "source_kind": r["source_kind"], "occurred_at": r["occurred_at"], "salience": r["salience"],
                      "surprise_nats": r["surprise_nats"], "related_refs": r["related_refs"] or [],
                      "label": now_label(r["source_kind"], r["label"], r["verdict"], r["payload_json"] or {})})
    return th._now_lines(th.FrameInputs(now=thought_at, orion_now={"shown_id": "x", "items": items}))


def as_then(sql, thought_at):
    """The catch-up reads count an episode as read once its read was closed. Then, not today."""
    part = "s.closed_at IS NOT NULL"
    assert part in sql
    return sql.replace(part, f"s.closed_at <= {_lit(thought_at)}")


def stretch_section(as_of, thought_at, floor):
    lo = max(floor, as_of - timedelta(days=30))
    raw = rows(as_then(CATCHUP_ROWS_SQL, thought_at), reader=CATCHUP_READER_KEY, lo=lo, as_of=as_of, kinds=sorted(cu.EPISODE_KINDS))
    light = [{**{k: r[k] for k in ("event_id", "source_kind", "closed")}, "occurred_at": ts(r["occurred_at"]),
              "ingested_at": ts(r["ingested_at"]),
              "payload": {k: r[k] for k in ("n_moved", "n_formed", "pr_number", "round_index")}} for r in raw]
    plan = cu.plan_stretch(light, lived_shown=ts(raw[0]["lived_shown"]) if raw else None)
    ids = [r["event_id"] for r in plan.frame]
    full = {r["event_id"]: {**r, "payload": r["payload_json"] or {}} for r in rows(NOW_BY_ID_SQL, ids=ids, own=[])} if ids else {}
    spans, counts = cu.gap_spans(plan, as_of), {}
    if spans:
        sensing = sorted(cu.SENSING_KINDS)
        for r in rows(as_then(CATCHUP_GAPS_SQL, thought_at), **{
                "reader": CATCHUP_READER_KEY, "lo": lo, "as_of": as_of, "from": [a for a, _ in spans], "to": [b for _, b in spans],
                "kinds": sorted({*cu.EPISODE_KINDS, *sensing}), "sensing": sensing, "split": cu.SPLIT_KIND}):
            got = counts.setdefault(spans[int(r["ord"]) - 1], {"sensing": {}, "already_read": 0, "last_sensing": None})
            if r["already_read"]:
                got["already_read"] += int(r["n"])
                continue
            got["sensing"][r["source_kind"]] = got["sensing"].get(r["source_kind"], 0) + int(r["n"])
            got["last_sensing"] = max(got["last_sensing"] or ts(r["last_at"]), ts(r["last_at"]))
    page = cu.build_catchup(plan, full, counts, since=lo, as_of=as_of)
    return stretch.stretch_lines(page, None), set(ids)


def schema_line(thought_at):
    got = rows("SELECT generated_at, self_model_json FROM substrate_attention_self_model WHERE generated_at <= %(at)s "
               "AND generated_at > %(lo)s ORDER BY generated_at DESC LIMIT 1", at=thought_at, lo=thought_at - timedelta(hours=1))
    row = {"generated_at": ts(got[0]["generated_at"]), "self_model_json": got[0]["self_model_json"]} if got else None
    return al.attention_schema_line(row, now=thought_at)


def said_before(records, thought_at):
    """Prime's words and concerns as kept after the thought before this one (Redis list orion:prime:readings)."""
    past = [r for r in records if ts(r["at"].replace("Z", "+00:00")) < thought_at]
    return max(past, key=lambda r: ts(r["at"].replace("Z", "+00:00"))) if past else None


def system_prompts():
    """Every system prompt today's code can build with the live kind of switches, by hash."""
    fams, err = load_families(ROOT / "config/physiology/families.yaml")
    assert fams is not None, err
    receptors = {f: c.receptors for f, c in fams.families.items() if c.receptors}
    words = [None, *(decide.Rule.of(h).words for h in (1, 2, 3, 4, 6, 12, 24))]
    out = set()
    for stretched, accept, run_now, words_in, rec in product((True, False), (True, False), (True, False), words, (receptors, None)):
        out.add(hashlib.sha256(th.system_prompt(
            rec, events=True, organ_replies=True, take_on=True, experiences=True, needs=True, evidence_clock=True, contest=True,
            stretch=stretched, processes=True, accept_threads=accept, to_juniper=True, run_now=run_now, decide_in=words_in,
        ).encode()).hexdigest())
    return out


# --------------------------------------------------------------------------- the sent prompts still on disk


class Mirror:
    """The raw bus log. No index but the row number, and rows are in time order: find the row by halving, read a short span."""

    def __init__(self):
        self.c = sqlite3.connect(f"file:{MIRROR}?mode=ro", uri=True, timeout=5)
        self.lo, self.first = self.c.execute("SELECT rowid, timestamp FROM bus_events ORDER BY rowid LIMIT 1").fetchone()
        self.hi = self.c.execute("SELECT max(rowid) FROM bus_events").fetchone()[0]

    def _at(self, when):
        a, b, want = self.lo, self.hi, when.astimezone(timezone.utc).isoformat()
        while a < b:
            m = (a + b) // 2
            r = self.c.execute("SELECT timestamp FROM bus_events WHERE rowid >= ? ORDER BY rowid LIMIT 1", (m,)).fetchone()
            a, b = (a, m) if r is None or r[0] >= want else (m + 1, b)
        return a

    def prompts(self, start, end):
        """(system, frame) of every call to Prime's own prompt in the span."""
        out = []
        for (raw,) in self.c.execute("SELECT envelope_json FROM bus_events WHERE rowid BETWEEN ? AND ? AND channel = ?",
                                     (self._at(start), self._at(end), CHANNEL)).fetchall():
            m = (json.loads(raw).get("payload") or {}).get("messages") or []
            if len(m) == 2 and m[0]["content"].startswith(th.SYSTEM_PROMPT[:60]) and m[1]["content"].startswith("Now: "):
                out.append((m[0]["content"], m[1]["content"]))
        return out


def shown_in(frame):
    return set(re.findall(r"\[experience:([^\]]+)\]", "\n".join(sections(frame).get(NOW_HEAD, []))))


def pct(x):
    return round(100 * x, 1)


def spread(values):
    v = sorted(values)
    return {"n": len(v), "lowest": v[0], "median": round(statistics.median(v), 1), "highest": v[-1]} if v else {"n": 0}


def main():
    now = datetime.now(timezone.utc)
    lo = now - timedelta(days=DAYS)
    reads = rows("SELECT s.shown_id, s.event_ids, s.shown_at, s.closed_at IS NOT NULL AS closed, a.thought_at FROM experience_shown s "
                 "LEFT JOIN prime_thought_attention a ON 'prime_thought:' || a.thought_id = s.reader_run_ref "
                 "WHERE s.reader_organ = 'prime' AND s.shown_at >= %(lo)s AND s.reader_run_ref LIKE 'prime_thought:%' "
                 "ORDER BY s.shown_at", lo=lo)
    # A read that is not closed never got an answer from the model, so there is no reading to ask again.
    closed = [r for r in reads if r["closed"]]
    out = {"read_at": now.isoformat(timespec="seconds"), "days": DAYS, "readings": len(reads), "answered": len(closed)}

    # 1a. Whole frames in the stored records: the frame's first line, then its first header. That first line is the thought's
    # time, so a frame of a real reading can be told from a made-up one in a test that somebody's record quotes.
    start_of_frame = r"Now: ([0-9T:.+-]{19,40})[\\n[:space:]]+" + CHANGED
    real = [ts(r["shown_at"]) + MARGIN for r in reads]
    out["frames_quoted_from_tests"] = {}
    like = " AND ".join(f"%s LIKE '%%{h}%%'" for h in (CHANGED, "HOW YOUR CONCERNS HAVE ENDED", LAST))
    out["stored_records_holding_a_whole_frame"] = {}
    for name, table, col, when in (
            ("harness turn records", "harness_turn_trace", "run_artifact::text", "created_at"),
            ("turn sightings", "cockpit_turn_sighting", "raw::text", "created_at"),
            ("mind runs", "mind_runs", "result_jsonb::text || request_summary_jsonb::text", "created_at_utc"),
            ("acts (prime thoughts)", "grammar_acts", "coalesce(outcome_note, '') || coalesce(test_before, '')", "opened_at"),
            ("temporal self events", "temporal_self_event", "coalesce(label, '') || coalesce(payload_json::text, '')", "occurred_at"),
            ("cognition traces", "cognition_traces", "steps::text", "\"timestamp\"")):
        sql = (f"SELECT DISTINCT (regexp_matches({col}, {_lit(start_of_frame)}, 'g'))[1] FROM {table} "
               f"WHERE {when} >= {_lit(lo)} AND " + like.replace("%s", f"({col})").replace("%%", "%"))
        try:
            times = [ts(x) for x in psql(sql).splitlines()]
            of_a_reading = sum(any(abs((x - r).total_seconds()) < 60 for r in real) for x in times)
            out["stored_records_holding_a_whole_frame"][name] = of_a_reading
            out["frames_quoted_from_tests"][name] = len(times) - of_a_reading
        except subprocess.CalledProcessError as exc:
            out["stored_records_holding_a_whole_frame"][name] = "cannot check: " + exc.stderr.strip().splitlines()[-1][:120]

    # 1b. The raw bus log.
    mirror = Mirror()
    since = ts(mirror.first)
    sent = {}
    print("postgres searched", datetime.now(timezone.utc) - now, file=sys.stderr)
    for r in closed:
        start = ts(r["shown_at"]) + MARGIN
        if start < since:
            continue
        found = [p for p in mirror.prompts(start - timedelta(seconds=5), start + timedelta(seconds=60)) if shown_in(p[1]) == set(r["event_ids"])]
        if found:
            sent[r["shown_id"]] = found[-1]
        print("bus log", len(sent), datetime.now(timezone.utc) - now, file=sys.stderr)
    inside = [r for r in closed if ts(r["shown_at"]) + MARGIN >= since]
    out["raw_bus_log"] = {"keeps_from": mirror.first[:19], "answered_readings_inside": len(inside), "sent_prompt_found": len(sent)}

    # 2. Rebuild and compare.
    ids = sorted({i for r in closed for i in r["event_ids"]})
    by_id = {r["event_id"]: r for n in range(0, len(ids), 500) for r in rows(NOW_BY_ID_SQL, ids=ids[n:n + 500], own=[])}
    records = [json.loads(x) for x in subprocess.run(
        ["docker", "exec", sys.argv[1] if len(sys.argv) > 1 else "orion-orion-athena-bus-core", "redis-cli", "--raw", "LRANGE", "orion:prime:readings", "0", "-1"],
        check=True, capture_output=True, text=True).stdout.splitlines() if x.strip()]
    floor = ts(rows(CATCHUP_FLOOR_SQL, reader=CATCHUP_READER_KEY)[0]["at"])
    systems = system_prompts()
    totals, got, seen, whole = (collections.Counter() for _ in range(4))
    shares, same_system, good, same_hash, concern_words = [], 0, 0, 0, {"kept": 0, "concerns": 0}
    now_lines = collections.Counter()
    for r in inside:
        if r["shown_id"] not in sent:
            continue
        system, frame = sent[r["shown_id"]]
        same_system += hashlib.sha256(system.encode()).hexdigest() in systems
        thought_at = ts(re.match(r"Now: (\S+)", frame).group(1))
        has = sections(frame)
        before = said_before(records, thought_at)
        built = {"Now": [f"Now: {thought_at.isoformat()}"] if r["thought_at"] and ts(r["thought_at"]) == thought_at else [],
                 NOW_HEAD: now_section(r["event_ids"], by_id, thought_at), SCHEMA: [schema_line(thought_at)],
                 STRETCH: stretch_section(ts(r["shown_at"]), thought_at, floor)[0],
                 LAST: before["reading"].split("\n") if before else []}
        n = hit = 0
        ok = {}
        for head, lines in has.items():
            size = sum(map(len, lines))
            # The header line itself is code's, so it always comes back.
            back = shared(lines, built.get(head, []) + (lines[:1] if lines[0].endswith(":") else []))
            totals[head] += size
            got[head] += back
            seen[head] += 1
            ok[head] = back == size
            whole[head] += ok[head]
            n, hit = n + size, hit + back
        mine = set(built[NOW_HEAD])
        for line in has.get(NOW_HEAD, [])[1:]:
            now_lines["same" if line in mine else "same but for the concern it is about" if line.split(" -- ABOUT YOUR CONCERN")[0] in mine
                      else "how many were left out" if line.startswith("(") else "different"] += 1
        for line in has.get(CONCERNS, []):
            if not line.startswith("- concern_id "):  # a concern's further lines: its standing, its time to decide, its promise
                continue
            concern_words["concerns"] += 1
            concern_words["kept"] += bool(before) and any(h["text"] and h["text"] in line for h in before["still_held"])
        shares.append(hit / n)
        same_hash += hit == n
        good += hit / n >= ENOUGH and all(ok.get(h, True) for h in MUST_BE_WHOLE)
    order = sorted(totals, key=lambda h: -totals[h])
    out["rebuilt_beside_sent"] = {
        "readings": len(shares), "identical_frames": same_hash, "well_enough": good,
        "system_prompt_same_hash_as_todays_code": same_system,
        "share_of_frame_that_comes_back_pct": spread([pct(s) for s in shares]),
        "sections": {h.strip("(: "): {"tried": h in TRIED, "readings": seen[h], "share_of_frame_pct": pct(totals[h] / sum(totals.values())),
                                      "comes_back_pct": pct(got[h] / totals[h]), "whole_in": whole[h]} for h in order},
        "lines_of_what_your_organs_lived": dict(now_lines),
        "concerns_whose_words_are_kept_after_the_thought_before": concern_words}

    # 3. Older readings.
    older = [r for r in closed if ts(r["shown_at"]) + MARGIN < since]
    out["older_readings"] = {"answered": len(older),
                             "shown_items_whose_row_is_still_there_pct": pct(sum(i in by_id for r in older for i in r["event_ids"]) / max(1, sum(len(r["event_ids"]) for r in older)))}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
