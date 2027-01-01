#!/usr/bin/env python3
"""Dry-run fold of one of Orion's core pages against live data. Writes NOTHING to the database.

Reads the same records the nightly fold reads (the page's ``FOLD_SPEC`` SQL, e.g.
orion/memory/pages/juniper.py or origin.py; read-only), makes the one
LLM call through llm-gateway's OpenAI passthrough on the fold route (memory_distill: the agent
seat on gpu1, leased per call), runs the deterministic cite check, and prints the page and the
check. ``--out`` also saves prompt, raw answer, page and check as JSON (the eval reads it).

    .venv/bin/python scripts/core_page_dry_run.py --page juniper --out /tmp/page_juniper_dry_run.json
    .venv/bin/python scripts/core_page_dry_run.py --page origin --sources-only
    .venv/bin/python scripts/core_page_dry_run.py --page lately --attempts 3 --no-page \
        --out ~/.orion/core_pages/lately_dry_run.json

``--out`` is written owner-only (mode 600): it holds private page text. ``--no-page`` keeps the page
text off stdout (only the check is printed), for runs whose output lands in a log or a transcript.

DSN: $ORION_PAGES_DSN, else services/orion-durable-runs/.env POSTGRES_URI with the container host
swapped for the host port (localhost:55432).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.memory.pages.fold import (  # noqa: E402
    CURRENT_PAGE_SQL, MAX_VERSION_SQL, PERSON_FACT_KIND, PRODUCED_BY, current_page_from_row, handle_map, retry_note,
    with_retry_note,
)
from orion.memory.pages.guard import drop_removed  # noqa: E402
from orion.memory.pages.guard_sql import RECORD_SQL, facts_to_check, gone_refs, ids_by_kind  # noqa: E402
from orion.memory.pages.referents import (  # noqa: E402
    ALIAS_PAIRS_SQL, alias_note, aliases_from_rows, apply_referent_check, prompt_current, referent_retry_note,
)
from orion.memory.pages.registry import FOLD_SPECS as SPECS  # noqa: E402


def default_dsn() -> str:
    if os.environ.get("ORION_PAGES_DSN"):
        return os.environ["ORION_PAGES_DSN"]
    for base in (REPO, Path("/mnt/scripts/Orion-Sapienform")):
        env = base / "services/orion-durable-runs/.env"
        if env.exists():
            for line in env.read_text().splitlines():
                if line.startswith("POSTGRES_URI="):
                    return line.split("=", 1)[1].strip().replace("@orion-athena-sql-db:5432", "@localhost:55432")
    raise SystemExit("no DSN: set ORION_PAGES_DSN")


def load(dsn: str, spec):
    import psycopg
    from psycopg.rows import dict_row

    params = {"cid": spec.concept_id, "by": PRODUCED_BY}
    with psycopg.connect(dsn, row_factory=dict_row) as conn:
        conn.read_only = True
        rows = {name: [dict(r) for r in conn.execute(sql).fetchall()] for name, sql in spec.source_sql.items()}
        current = conn.execute(CURRENT_PAGE_SQL, params).fetchone()
        top = conn.execute(MAX_VERSION_SQL, params).fetchone()
        # Same pairs the nightly fold reads (issue #4428): names the records hold as one referent.
        aliases = aliases_from_rows([dict(r) for r in conn.execute(ALIAS_PAIRS_SQL).fetchall()])
    return rows, current, int((top or {}).get("v") or 0), aliases


def removed_facts(dsn: str, current, sources) -> set[str]:
    """The person facts the stored page cites that are no longer live (issue #5328), as the nightly fold reads them."""
    import psycopg
    from psycopg.rows import dict_row

    refs = facts_to_check(current.content, sources) if current is not None else []
    if not refs:
        return set()
    with psycopg.connect(dsn, row_factory=dict_row) as conn:
        conn.read_only = True
        rows = conn.execute(RECORD_SQL[PERSON_FACT_KIND], {"ids": ids_by_kind(refs)[PERSON_FACT_KIND]}).fetchall()
    return gone_refs(refs, rows, datetime.now(timezone.utc))


def call_gateway(url: str, route: str, prompt: str, *, max_tokens: int, timeout: float,
                 temperature: float = 0.3, queue_wait: float = 1800.0,
                 headers: dict[str, str] | None = None) -> dict:
    import httpx

    started = time.monotonic()
    # The HTTP passthrough waits at most ~60 s for a pool lease; a busy seat answers 503 (reason
    # "deadline"). Wait and ask again, up to ``queue_wait`` seconds in all, like the bus path's longer budget.
    while True:
        sent = {"X-Orion-Caller": "core-page-dry-run", **(headers or {})}
        resp = httpx.post(f"{url.rstrip('/')}/v1/chat/completions", timeout=timeout, headers=sent, json={
            "model": route, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": temperature, "chat_template_kwargs": {"enable_thinking": False}})
        if resp.status_code == 503 and time.monotonic() - started < queue_wait:
            time.sleep(15.0)
            continue
        break
    resp.raise_for_status()
    body = resp.json()
    choice = (body.get("choices") or [{}])[0]
    return {"text": (choice.get("message") or {}).get("content") or "", "model": body.get("model"),
            "finish_reason": choice.get("finish_reason"), "usage": body.get("usage"),
            "latency_ms": int((time.monotonic() - started) * 1000)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--page", choices=sorted(SPECS), default="juniper")
    ap.add_argument("--sources-only", action="store_true", help="print source counts and the prompt; no LLM call")
    ap.add_argument("--gateway", default=os.environ.get("ORION_GATEWAY_URL", "http://localhost:8210"))
    ap.add_argument("--route", default="memory_distill")
    ap.add_argument("--max-tokens", type=int, default=3000)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--attempts", type=int, default=1, help="re-ask on a failed check, like the nightly window")
    ap.add_argument("--out", help="save prompt, raw answer, page and check as JSON (mode 600)")
    ap.add_argument("--no-page", action="store_true", help="do not print the page text, only the check")
    ap.add_argument("--assume-removed", action="append", default=[], metavar="FACT_ID",
                    help="fold as if this person_fact were already removed (repeatable); nothing is written")
    args = ap.parse_args()
    if args.route.startswith(("fast", "quick", "metacog")):
        raise SystemExit("the page fold never runs on the fast or metacog lanes")

    spec = SPECS[args.page]
    rows, current_row, top, aliases = load(default_dsn(), spec)
    assumed = {f"{PERSON_FACT_KIND}:{i}" for i in args.assume_removed}
    sources = [src for src in spec.sources(rows) if src.ref not in assumed]
    current = current_page_from_row(current_row)
    handles = handle_map(sources)
    kept, removed_dropped = drop_removed(current, removed_facts(default_dsn(), current, sources) | assumed)
    shown, alias_dropped = prompt_current(kept, aliases, sources)
    prompt = with_retry_note(spec.prompt(sources, shown), alias_note(aliases))
    kinds = {}
    for src in sources:
        kinds[src.kind] = kinds.get(src.kind, 0) + 1
    print(f"page={spec.concept_id} rows={ {k: len(v) for k, v in rows.items()} } sources={len(sources)} {kinds} "
          f"prompt_chars={len(prompt)} current_version={current.version if current else None} "
          f"name_aliases={len(aliases)} alias_sentences_dropped={alias_dropped} "
          f"removed_fact_sentences_dropped={removed_dropped} "
          f"alias_page_all_dropped={kept is not None and shown is None}", file=sys.stderr)
    if args.sources_only:
        print(prompt)
        return 0
    tries = []
    note = None   # like the nightly fold: an over-cap retry says the word count and asks for less
    for attempt in range(1, max(1, args.attempts) + 1):
        reply = call_gateway(args.gateway, args.route, with_retry_note(prompt, note), max_tokens=args.max_tokens,
                             timeout=args.timeout)
        check = apply_referent_check(spec.check(reply["text"], handles), aliases, handles)
        tries.append({"attempt": attempt, "reply": reply, "check": check.as_dict(), "errors": check.errors})
        print(f"attempt {attempt}: model={reply['model']} latency_ms={reply['latency_ms']} "
              f"finish={reply['finish_reason']} check={json.dumps(check.as_dict())}", file=sys.stderr)
        if check.ok:
            break
        for err in check.errors[:10]:
            print(f"  - {err}", file=sys.stderr)
        note = "\n".join(n for n in (retry_note(check.errors, check.sentence_count),
                                      referent_retry_note(check.errors, aliases)) if n) or None
    print("\n=== %s (would be version %d; NOT written) ===\n" % (spec.concept_id, top + 1))
    print("(page text withheld: --no-page)" if args.no_page else check.clean_text)
    print("\n=== check ===")
    print(json.dumps({**check.as_dict(), "errors": check.errors}, indent=2))
    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        # Owner-only from the first byte: the page quotes private records.
        fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps({
            "page": spec.concept_id, "would_be_version": top + 1, "sources": len(sources), "prompt": prompt, "attempts": tries,
            "page_text": check.clean_text, "stored_text": check.stored_text, "refs": check.refs,
            "check": {**check.as_dict(), "errors": check.errors}}, indent=2, default=str))
    return 0 if check.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
