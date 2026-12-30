#!/usr/bin/env python3
"""Does any memory in Juniper's voice rest on words somebody else said? Read only, prints counts and nothing else.

Acceptance check 3 of docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md. It looks only at what was made
after --since (give the time the first pull request went live):

  checked     memories in Juniper's voices whose quoted chat message has a recorded speaker
  wrong       of those, the ones that quote somebody else's message, or none of hers. Must be 0
  no speaker  chat messages stored without a speaker. Must be 0. A row with no prompt has no words to give anybody, and
              one with no source is an automatic entry, not chat (orion/memory/episode/name_aliases.py)

While nobody else has spoken there is nothing to judge, and that is never a pass.

    python scripts/check_who_said_memories.py --since 2027-01-02T09:00:00-07:00

Exit code: 0 passed, 1 failed, 2 nothing to judge yet, 3 the database could not be read.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orion.memory.episode.validate import JUNIPER_VOICES  # noqa: E402
from orion.schemas.said import SPEAKER_ORION, words_are_junipers_sql  # noqa: E402

PASSED, FAILED, NOTHING_YET, UNREADABLE = 0, 1, 2, 3
_VOICES = ", ".join(f"'{v}'" for v in sorted(JUNIPER_VOICES))
_SOMEBODY = f"(c.speaker IS DISTINCT FROM '{SPEAKER_ORION}' AND NOT {words_are_junipers_sql('c')})"
COUNTS_SQL = f"""
WITH cited AS (
  SELECT m.memory_id, bool_or({_SOMEBODY}) AS quotes_somebody, bool_or({words_are_junipers_sql('c')}) AS quotes_her
  FROM episode_memory m
  JOIN episode_memory_evidence e ON e.memory_id = m.memory_id AND e.verified AND e.source_kind = 'chat_prompt'
  JOIN chat_history_log c ON c.correlation_id = e.source_id AND c.speaker IS NOT NULL
  WHERE m.voice IN ({_VOICES}) AND m.created_at >= '{{since}}'::timestamptz
  GROUP BY m.memory_id
), said AS (SELECT * FROM chat_history_log c WHERE c.created_at >= '{{since}}'::timestamptz AT TIME ZONE 'UTC')
SELECT json_build_object(
  'checked', (SELECT count(*) FROM cited),
  'wrong', (SELECT count(*) FROM cited WHERE quotes_somebody OR NOT quotes_her),
  'no_speaker', (SELECT count(*) FROM said c WHERE c.speaker IS NULL AND c.source IS NOT NULL
                 AND length(trim(coalesce(c.prompt, ''))) > 0),
  'somebody_else', (SELECT count(*) FROM said c WHERE {_SOMEBODY})) AS counts
"""


def judge(counts: dict[str, int]) -> tuple[int, str]:
    numbers = (f"checked {counts['checked']}, wrong {counts['wrong']}, chat messages with no speaker {counts['no_speaker']}, "
               f"messages from somebody else {counts['somebody_else']}")
    if counts["wrong"] or counts["no_speaker"]:
        return FAILED, f"FAILED: {numbers}"
    if not counts["somebody_else"]:
        return NOTHING_YET, f"nothing to judge yet, nobody else has spoken: {numbers}"
    return PASSED, f"passed: {numbers}"


def check(since: datetime, fetch: Callable[[str], Any]) -> tuple[int, str]:
    """``fetch`` runs one SELECT and gives back its single json value."""
    if since.tzinfo is None:
        raise ValueError("--since needs its offset, such as 2027-01-02T09:00:00-07:00")
    return judge(fetch(COUNTS_SQL.format(since=since.astimezone(timezone.utc).isoformat())))


def host_fetch(sql: str) -> Any:
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    out, code = ReadOnlyPsql().run(sql, ["-At"])
    if code != 0:
        raise RuntimeError(f"the database read failed (psql exit {code}): {out.strip()[:300]}")
    return json.loads(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--since", required=True, type=datetime.fromisoformat, help="ISO time with its offset")
    try:
        code, text = check(parser.parse_args().since, host_fetch)
    except (RuntimeError, ValueError) as exc:
        code, text = UNREADABLE, str(exc)
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
