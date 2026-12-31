#!/usr/bin/env python3
"""Open (or supersede) a Hub eval_label_review ask for the pending voice-mirror spot-check.

Host-side: reads ~/.orion/evals/voice_mirror and writes Postgres. Hub needs no ~/.orion mount.

Usage:
  ORION_READONLY_PG_DSN=... python3 scripts/analysis/open_voice_mirror_spot_ask.py
  # or RECALL_PG_DSN / DATABASE_URL (writer needed for INSERT)

Uses the committed quality record's pending habit + sample when --sample-hash is omitted.
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HUB = REPO / "services" / "orion-hub"
sys.path.insert(0, str(REPO))

import importlib.util

from orion.personality.voice_habits import MIN_REPLY_CHARS, load_quality  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    # Sibling imports inside check_voice_habit_labels need this dir on path.
    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec.loader.exec_module(mod)
    return mod


labels_cli = _load_module(
    "check_voice_habit_labels",
    Path(__file__).resolve().parent / "check_voice_habit_labels.py",
)
_elr = _load_module("eval_label_review", HUB / "scripts" / "eval_label_review.py")
EVAL_LABEL_REVIEW_KIND = _elr.EVAL_LABEL_REVIEW_KIND
PRODUCER_VOICE_MIRROR = _elr.PRODUCER_VOICE_MIRROR
expires_at_default = _elr.expires_at_default
open_question_line = _elr.open_question_line
source_ref = _elr.source_ref


def _dsn() -> str:
    for key in ("RECALL_PG_DSN", "DATABASE_URL", "ORION_PG_DSN", "POSTGRES_URI"):
        val = (os.environ.get(key) or "").strip()
        if val:
            return val
    raise SystemExit("set RECALL_PG_DSN (or DATABASE_URL) for Hub's Postgres")


def _pending_from_quality() -> tuple[str, str]:
    q = load_quality()
    habits = (q or {}).get("habits") or {}
    for name, rec in habits.items():
        labels = (rec or {}).get("labels") or {}
        if labels.get("spot_check_status") == "pending":
            sample = ((rec or {}).get("sample") or {}).get("sample_sha256")
            if sample:
                return name, str(sample)
    raise SystemExit("no habit with spot_check_status=pending in voice_habits_quality.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample-hash", help="voice-mirror sample sha256 (default: pending from quality)")
    ap.add_argument("--habit", default="", help="habit name (default: pending from quality)")
    ap.add_argument("--dsn", default="", help="Postgres DSN override")
    ap.add_argument(
        "--reopen",
        action="store_true",
        help="delete expired/dismissed ask with the same deterministic id and insert fresh "
        "(same source_ref+list_sha → same ten spot items; no new list)",
    )
    args = ap.parse_args()

    if args.sample_hash and args.habit:
        habit, sample = args.habit, args.sample_hash
    else:
        habit, sample = _pending_from_quality()
        if args.habit:
            habit = args.habit
        if args.sample_hash:
            sample = args.sample_hash

    meta, label_rows = labels_cli.load_labels(sample)
    if habit not in meta.get("habits", []):
        raise SystemExit(f"habit {habit} not in label round for {sample[:12]}")
    items = labels_cli.spot_items(label_rows, sample, habits=meta["habits"])
    items = [it for it in items if it["habit"] == habit]
    if len(items) != 10:
        raise SystemExit(f"expected 10 spot items for {habit}, got {len(items)}")

    spotlist_path = labels_cli.eval_root() / "labels" / f"{sample}.spotlist.json"
    if not spotlist_path.exists():
        # markdown sha is the list freeze
        list_sha = labels_cli._file_sha(labels_cli._spot_list_path(sample))
    else:
        import json
        list_sha = json.loads(spotlist_path.read_text()).get("list_sha256") or labels_cli._file_sha(
            labels_cli._spot_list_path(sample)
        )
    if not list_sha or len(list_sha) != 64:
        raise SystemExit("could not resolve spot list_sha256; run spot-list first")

    sample_obj = labels_cli.load_sample(sample)
    window_start, window_end = labels_cli._sample_window(sample_obj)

    ref = source_ref(PRODUCER_VOICE_MIRROR, sample)
    ask_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"eval_label_review:{ref}:{list_sha}"))
    question = open_question_line(habit)
    expires = expires_at_default()

    import json as _json

    import psycopg

    dsn = args.dsn or _dsn()
    with psycopg.connect(dsn) as conn:
        with conn.transaction():
            # Supersede any open ask for this source_ref with a different list.
            conn.execute(
                """
                UPDATE orion_ask
                SET status = 'expired',
                    answer_detail = COALESCE(answer_detail, '{}'::jsonb)
                                   || jsonb_build_object('superseded_by_ask_id', %s::text)
                WHERE source_kind = %s AND source_ref = %s AND status = 'open'
                  AND ask_id <> %s
                """,
                (ask_id, EVAL_LABEL_REVIEW_KIND, ref, ask_id),
            )
            existing = conn.execute(
                "SELECT ask_id, status FROM orion_ask WHERE ask_id = %s",
                (ask_id,),
            ).fetchone()
            if existing and existing[1] == "open":
                print(f"already open ask_id={ask_id} source_ref={ref}")
                return 0
            if existing and existing[1] in ("expired", "dismissed") and args.reopen:
                # CASCADE drops eval_label_review_state + items; same uuid5 id, same ten replies.
                conn.execute("DELETE FROM orion_ask WHERE ask_id = %s", (ask_id,))
                print(f"reopen: deleted prior status={existing[1]} ask_id={ask_id}")
            elif existing:
                raise SystemExit(
                    f"ask_id {ask_id} exists with status={existing[1]}; "
                    "pass --reopen for expired/dismissed, or pick a new list"
                )

            evidence = _json.dumps([f"spot_list_sha256:{list_sha}", f"habit:{habit}"])
            conn.execute(
                """
                INSERT INTO orion_ask (
                    ask_id, asked_of, question, evidence_refs, status, created_at, expires_at,
                    source_kind, source_ref, image_refs
                ) VALUES (
                    %s, 'juniper', %s, %s::jsonb, 'open', now(), %s, %s, %s, '[]'::jsonb
                )
                """,
                (
                    ask_id,
                    question,
                    evidence,
                    expires,
                    EVAL_LABEL_REVIEW_KIND,
                    ref,
                ),
            )
            conn.execute(
                """
                INSERT INTO eval_label_review_state (
                    ask_id, producer, sample_sha256, habit, list_sha256,
                    window_start, window_end, min_reply_chars
                ) VALUES (%s, %s, %s, %s, %s, %s::timestamptz, %s::timestamptz, %s)
                """,
                (
                    ask_id,
                    PRODUCER_VOICE_MIRROR,
                    sample,
                    habit,
                    list_sha,
                    window_start,
                    window_end,
                    MIN_REPLY_CHARS,
                ),
            )
            for i, it in enumerate(items, start=1):
                conn.execute(
                    """
                    INSERT INTO eval_label_review_item (
                        ask_id, item_index, correlation_id, habit, labeler_says, certainty
                    ) VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (ask_id, i, it["correlation_id"], it["habit"], bool(it["label"]), it.get("certainty")),
                )
        print(f"opened ask_id={ask_id}")
        print(f"  source_ref={ref}")
        print(f"  habit={habit} list_sha256={list_sha[:16]}… items={len(items)}")
        print(f"  expires_at={expires.isoformat()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
