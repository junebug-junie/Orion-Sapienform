"""The test material: messages to search (docs) and new messages that may bring one back (probes).

A doc is ``{id, at, text}``. A probe is ``{id, kind, at, text, gold, cluster, context}``. A probe
only ever sees docs from more than six hours before it (``visible``): the conversation it sits in is
already in front of Orion, and finding that again is not a reminder.
"""
from __future__ import annotations

import json
import os
import random
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

INVENTED = Path(__file__).with_name("invented_days.json")
START = datetime(2031, 3, 1, 9, 0, tzinfo=timezone.utc)
SEED = 20261225
DAYS = 28
# Real rows to search and to ask with: the source and prefix the lived-memory replay eval uses for Juniper's
# own messages, and at least 40 characters. The other rows of those sessions are exported for context only.
REAL_WHERE = "source = 'hub_orion' and prompt not like 'Orion — %' and length(trim(prompt)) >= 40"
CURRENT = timedelta(hours=6)      # recall's own idea of "this conversation" (lived_rewrite.CONTEXT_WINDOW)
LONG_MESSAGE = 1500               # past this, live recall does not rewrite (REWRITE_MAX_MESSAGE_CHARS)
REAL_PROBES = 300
MAX_DOC_CHARS = 1200
CONTEXT_TURNS = 3


def build_invented(seed: int = SEED) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sixty invented threads told across four weeks, several open on any one day, then the probes."""
    raw = json.loads(INVENTED.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    placed: list[tuple[datetime, str, str]] = []
    for story in raw["stories"]:
        day = rng.randrange(0, DAYS - 6)
        for i, text in enumerate(story["thread"]):
            at = START + timedelta(days=day, minutes=rng.randrange(0, 720))
            placed.append((at, f"{story['id']}-{i}", text))
            day += rng.randint(1, 3)
    for i, text in enumerate(raw["filler"]):
        placed.append((START + timedelta(days=rng.randrange(DAYS), minutes=rng.randrange(720)), f"f{i:02d}", text))
    placed.sort()
    docs = [{"id": did, "at": at.isoformat(), "text": text} for at, did, text in placed]

    asks = []
    for story in raw["stories"]:
        gold = [f"{story['id']}-{i}" for i in range(len(story["thread"]))]
        asks += [("back", story["back"], gold, story["id"]), ("echo", story["echo"], gold, story["id"])]
    asks += [("none", text, [], f"n{i:02d}") for i, text in enumerate(raw["none"])]
    rng.shuffle(asks)
    after = START + timedelta(days=DAYS + 1)
    probes = [{"id": f"{cluster}-{kind}", "kind": kind, "at": (after + timedelta(minutes=9 * i)).isoformat(),
               "text": text, "gold": gold, "cluster": cluster, "context": []}
              for i, (kind, text, gold, cluster) in enumerate(asks)]
    return docs, probes


def visible(docs: list[dict[str, Any]], probe: dict[str, Any]) -> list[dict[str, Any]]:
    """Docs from before the probe's own conversation. Never the probe, never the last six hours."""
    cut = datetime.fromisoformat(probe["at"]) - CURRENT
    return [d for d in docs if datetime.fromisoformat(d["at"]) < cut]


def real_sql() -> str:
    """One read-only statement: one JSON object a line. Run through scripts/orion_sql_read.py's own door."""
    return ("select json_build_object('id', id, 'at', created_at, 'session', session_id, 'text', prompt, "
            f"'reply', left(response, 300), 'use', ({REAL_WHERE})) from chat_history_log "
            "where length(trim(coalesce(prompt, ''))) > 0 and session_id in "
            "(select session_id from chat_history_log where source = 'hub_orion') order by created_at, id")


def real_from_rows(rows: list[dict[str, Any]], n_probes: int = REAL_PROBES,
                   ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rows marked ``use`` are docs, and the newest ``n_probes`` of them are probes, each clustered by its day.
    Every row can be context, as in live recall: the last three turns of the session within six hours."""
    clean = []
    for row in rows:
        at = datetime.fromisoformat(str(row["at"]))
        at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
        clean.append({**row, "id": str(row["id"]), "at": at.isoformat(), "text": " ".join(str(row["text"]).split())})
    used = [i for i, r in enumerate(clean) if r["use"]]
    docs = [{"id": clean[i]["id"], "at": clean[i]["at"], "text": clean[i]["text"][:MAX_DOC_CHARS]} for i in used]
    probes = []
    for i in used[1:][-n_probes:]:
        row = clean[i]
        now = datetime.fromisoformat(row["at"])
        near = [r for r in clean[:i] if r["session"] == row["session"] and r["text"] != row["text"]
                and now - datetime.fromisoformat(r["at"]) <= CURRENT]
        probes.append({"id": row["id"], "kind": "real", "at": row["at"], "text": row["text"][:MAX_DOC_CHARS],
                       "gold": [], "cluster": row["at"][:10], "long": len(row["text"]) > LONG_MESSAGE,
                       "context": [{"user": r["text"][:300], "orion": str(r.get("reply") or "")}
                                   for r in near[-CONTEXT_TURNS:]]})
    return docs, probes


def write_private(path: Path, rows: list[dict[str, Any]]) -> None:
    """JSONL that only its owner can read. Refuses to write inside a git checkout: the repo is public."""
    path = path.expanduser().resolve()
    for parent in path.parents:
        if (parent / ".git").exists():
            raise ValueError(f"{path} is inside a git checkout; private files stay outside the repo")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, stat.S_IRUSR | stat.S_IWUSR)
    os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path.expanduser(), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
