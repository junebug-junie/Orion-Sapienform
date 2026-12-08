#!/usr/bin/env python3
"""Replay eval for the Epic 4 continuity self-echo bound.

The thread SHAPES are live (line kinds, lengths, authors from chat_history_log columns); the
TEXT is synthetic filler of the same length, so this measures the composer's arithmetic on
real shapes, not live behavior. The live "before" numbers come from
scripts/measure_continuity_self_echo.py. Runs with the live profile and settings.

Replays the shape of every Hub turn's continuity thread from 2026-12-01..07 (line kinds and
lengths only, recorded in fixtures/continuity_self_echo_shapes_2026-12-01_07.json; authors
were taken from chat_history_log columns) through render_continuity_bundle with synthetic
text of the same lengths, and reports Orion's share of the thread after the composer.

  python3 services/orion-recall/evals/run_continuity_self_echo_replay_eval.py
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_RECALL_ROOT = _HERE.parent
_REPO = _RECALL_ROOT.parents[1]
for p in (str(_RECALL_ROOT), str(_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app import continuity_authorship as ca  # noqa: E402
from app import sql_chat  # noqa: E402
from app.fusion import render_continuity_bundle  # noqa: E402
from app.profiles import get_profile  # noqa: E402
from app.settings import settings  # noqa: E402

FIXTURE = _HERE / "fixtures" / "continuity_self_echo_shapes_2026-12-01_07.json"


def live_profile() -> dict:
    """chat.continuity.v1 exactly as worker.process_recall runs it: the YAML profile (6 rows,
    max 4 per source), then the worker's overrides from settings (the YAML's
    render_budget_tokens is overridden by RECALL_CONTINUITY_RENDER_BUDGET, 1200 live)."""
    profile = dict(get_profile("chat.continuity.v1"))
    profile["sql_since_minutes"] = settings.RECALL_CONTINUITY_SQL_MINUTES
    profile["render_budget_tokens"] = settings.RECALL_CONTINUITY_RENDER_BUDGET
    profile["continuity_self_echo_bound_enabled"] = settings.RECALL_CONTINUITY_SELF_ECHO_BOUND_ENABLED
    profile["continuity_max_orion_share"] = settings.RECALL_CONTINUITY_MAX_ORION_SHARE
    profile["continuity_orion_floor_chars"] = settings.RECALL_CONTINUITY_ORION_FLOOR_CHARS
    return profile


PROFILE = live_profile()
OUTREACH = {"unsolicited": True}
ROOM = {"external_responder": {"participant_kind": "peer_ai", "participant_name": "Claude"}}


def _text(tag: str, n: int) -> str:
    unit = f"{tag} said a plain sentence here. "
    return (unit * (n // len(unit) + 1))[:n].strip() or tag


def _rows(lines: list) -> list[dict]:
    rows = []
    for i, line in enumerate(lines):
        kind, ts = line[0], 1000.0 - i
        rid = f"r{i}"
        if kind == "pair":
            rows.append({"correlation_id": rid, "prompt": _text(f"Juniper{i}", line[1]), "response": _text(f"Orion{i}", line[2]), "created_at": ts})
        elif kind == "user":
            rows.append({"correlation_id": rid, "prompt": _text(f"Juniper{i}", line[1]), "response": "ok", "created_at": ts})
        elif kind == "outreach":
            rows.append({"correlation_id": rid, "prompt": "", "response": _text(f"Orion{i}", line[1]), "created_at": ts, "client_meta": OUTREACH})
        elif kind == "peer":
            rows.append({"correlation_id": rid, "prompt": "", "response": _text(f"Claude{i}", line[1]), "created_at": ts, "client_meta": ROOM})
        else:
            rows.append({"correlation_id": rid, "prompt": "", "response": _text(f"Orion{i}", line[1]), "created_at": ts})
    return rows


class _Conn:
    def __init__(self, rows):
        self._rows = rows

    async def fetch(self, query):
        return self._rows

    async def close(self):
        return None


def replay_turn(lines: list, *, bound: bool = True) -> dict:
    rows = _rows(lines)

    async def _connect(_dsn):
        return _Conn(rows)

    saved = sql_chat.asyncpg
    sql_chat.asyncpg = type("_AsyncPg", (), {"connect": staticmethod(_connect)})
    try:
        items = asyncio.run(
            sql_chat.fetch_chat_history_pairs(
                limit=int(PROFILE["sql_chat_top_k"]), since_minutes=int(PROFILE["sql_since_minutes"])
            )
        )
    finally:
        sql_chat.asyncpg = saved
    cands = [
        {"id": it.id, "source": "sql_chat", "source_ref": it.source_ref, "text": it.text, "ts": it.ts,
         "tags": ["sql", "chat", "pairs"] + ca.author_tags(it.author, it.author_name), "score": 0.75}
        for it in items
    ]
    bundle, _ = render_continuity_bundle(
        candidates=cands, profile={**PROFILE, "continuity_self_echo_bound_enabled": bound}, query_text=""
    )
    stamp = dict((bundle.stats.diagnostic or {}).get("continuity_authorship") or {})
    ts = [it.ts or 0.0 for it in bundle.items]
    stamp["time_ordered"] = ts == sorted(ts)
    return stamp


def run() -> dict:
    data = json.loads(FIXTURE.read_text())
    out = []
    for turn in data["turns"]:
        after = replay_turn(turn["lines"])
        out.append({"at": turn["at"], "in_window": turn["in_window"], **after})
    def agg(rs):
        user = sum(r.get("user_chars", 0) for r in rs)
        orion = sum(r.get("orion_reply_chars", 0) + r.get("orion_unprompted_chars", 0) for r in rs)
        floor_cases = [r for r in rs if (r.get("orion_share") or 0) > r.get("max_share", 0.25)]
        return {
            "turns": len(rs),
            "orion_share_chars": round(orion / (orion + user), 4) if orion + user else None,
            "orion_reply_chars": sum(r.get("orion_reply_chars", 0) for r in rs),
            "turns_bound_fired": sum(1 for r in rs if r.get("bound_fired")),
            "turns_allowance_from_floor": sum(1 for r in rs if r.get("allowance_from") == "floor" and r.get("bound_fired")),
            "turns_over_cap": len(floor_cases),
            # Orion r3 q2/q3: acceptance is chars vs allowance; share is undefined without user words.
            "turns_over_allowance": sum(1 for r in rs if r.get("over_allowance")),
            "turns_outreach_only": sum(1 for r in rs if r.get("outreach_only")),
            "fired_turns_share_over_max": sum(
                1 for r in rs
                if r.get("bound_fired") and r.get("orion_share") is not None and r["orion_share"] > r.get("max_share", 1.0)
            ),
            "turns_over_cap_outside_floor": sum(
                1 for r in floor_cases
                if r.get("orion_reply_chars", 0) + r.get("orion_unprompted_chars", 0)
                > max(r.get("floor_chars", 280), r.get("allowance_chars", 0))
            ),
            "turns_latest_user_dropped": sum(1 for r in rs if not r.get("latest_user_line_kept", True)),
            "turns_out_of_time_order": sum(1 for r in rs if not r.get("time_ordered", True)),
        }
    return {"all": agg(out), "window_2026_12_03_evening": agg([r for r in out if r["in_window"]]), "turns": out}


if __name__ == "__main__":
    res = run()
    print(json.dumps({k: v for k, v in res.items() if k != "turns"}, indent=2))
