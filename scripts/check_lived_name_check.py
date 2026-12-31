#!/usr/bin/env python3
"""Live readout and floor for the lived-name check (PR #4671, Orion r1 q8/q9). Read only, as orion_readonly.

    python3 scripts/check_lived_name_check.py            # last 7 days
    python3 scripts/check_lived_name_check.py --days 1

Every query goes through scripts/orion_sql_read.py (orion_readonly, BEGIN READ ONLY, one statement), so
Orion can rerun each number. It prints:

- pairs: what the governor and the fold load (ALIAS_PAIRS_SQL), and the rename-pass rows they come from;
- minted: every pair by who minted it (issue #4705): "operator" (a reviewed rename pass, prompt_version
  rename_alias.*) or "juniper_chat" (a rename Juniper stated herself in chat), with the chat turn id that
  holds both names, the successor row, and "refused" with the reason when the pair is not a rule (a
  "(formerly X)" no message of hers backs, or a person's name). Names and ids only, never statements;
- turns: harness_turn_trace.run_artifact->'lived_name_check' by status, with rewrites, annotations,
  held-back rewrites and two-name sentences;
- folds: memory_page_fold_attempt rows whose error_kinds hold a referent kind or an alias drop note.

Floor (exit 1): rename-pass rows exist but the pairs query finds none; or a turn traced status "empty"
while pairs exist; or the newest traced turn read "unavailable"; or more than one in ten traced turns
read "unavailable". No traced turn yet is not a failure (the governor change is not deployed): it prints
that and exits 0. The single-turn signal is that turn's own trace status (run_artifact->'lived_name_check'
->>'status' = 'unavailable') plus the governor log line lived_names_load_slow / lived_names_load_failed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from orion.memory.episode.name_aliases import (  # noqa: E402
    ALIAS_PAIRS_SQL, JUNIPER_CHAT_SOURCES, MINTED_BY_PREFIX, OPERATOR_ALIAS_PAIRS_SQL, aliases_from_rows, minted_pairs,
)
from orion.schemas.said import speaker_is_juniper_sql  # noqa: E402
import orion_sql_read  # noqa: E402

REFERENT_KINDS = ("one_referent_as_two", "former_name_as_living", "name_aliases_unreadable",
                  "alias_sentences_dropped", "alias_page_all_dropped")


def queries(days: int) -> dict[str, str]:
    pairs = ALIAS_PAIRS_SQL.replace("%%", "%")
    kinds = ", ".join(f"'{k}'" for k in REFERENT_KINDS)
    return {
        "pair_rows": f"SELECT coalesce(json_agg(p), '[]') FROM ({pairs}) p",
        "operator_pair_rows": ("SELECT coalesce(json_agg(p), '[]') FROM "
                               f"({OPERATOR_ALIAS_PAIRS_SQL.replace('%%', '%')}) p"),
        # Turns she typed (a prompt, not her side exchange with Claude), by source, over a fixed 45 days: the
        # mint path reads only JUNIPER_CHAT_SOURCES, so a typed prompt anywhere else is a rename it cannot see
        # (PR #4784, Orion r1 q2).
        "typed_sources": ("SELECT coalesce(json_object_agg(s, n), '{}') FROM (SELECT coalesce(source, '') AS s, "
                          "count(*) AS n FROM chat_history_log WHERE coalesce(prompt, '') <> '' "
                          f"AND coalesce(client_meta->>'room_claude', '') = '' AND {speaker_is_juniper_sql()} "
                          f"AND created_at > now() - interval '{TYPED_SOURCE_DAYS} days' GROUP BY 1) t"),
        "rename_rows": ("SELECT count(*) FROM episode_memory WHERE status = 'active' "
                        f"AND prompt_version LIKE '{MINTED_BY_PREFIX}%'"),
        "turns": ("SELECT coalesce(json_agg(t), '[]') FROM (SELECT run_artifact->'lived_name_check'->>'status' AS status, "
                  "count(*) AS turns, "
                  "count(*) FILTER (WHERE (run_artifact->'lived_name_check'->>'fired')::boolean) AS fired, "
                  "coalesce(sum((run_artifact->'lived_name_check'->>'two_name_sentences')::int), 0) AS two_name, "
                  "coalesce(sum((run_artifact->'lived_name_check'->>'skipped_user_named')::int), 0) AS held_back "
                  "FROM harness_turn_trace WHERE run_artifact ? 'lived_name_check' "
                  f"AND created_at > now() - interval '{int(days)} days' GROUP BY 1 ORDER BY 1) t"),
        "latest": ("SELECT coalesce(run_artifact->'lived_name_check'->>'status', '') FROM harness_turn_trace "
                   "WHERE run_artifact ? 'lived_name_check' ORDER BY created_at DESC LIMIT 1"),
        "folds": ("SELECT coalesce(json_agg(f), '[]') FROM (SELECT concept_id, k AS kind, count(*) AS attempts "
                  "FROM memory_page_fold_attempt, unnest(error_kinds) k "
                  f"WHERE k IN ({kinds}) AND attempted_at > now() - interval '{int(days)} days' "
                  "GROUP BY 1, 2 ORDER BY 1, 2) f"),
    }


def read(query: str) -> str:
    proc = subprocess.run(orion_sql_read.argv(orion_sql_read.check(query)), capture_output=True, text=True,
                          timeout=90, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"exit {proc.returncode}")
    return proc.stdout.strip()


TYPED_SOURCE_DAYS = 45


def source_floor(typed: dict[str, int]) -> list[str]:
    """Typed prompts in a source the mint path ignores. Empty: every typed turn is one it can read."""
    blind = {s or "NULL": n for s, n in typed.items() if s not in JUNIPER_CHAT_SOURCES and n}
    return [f"{n} typed prompts in source {s} the rename mint path never reads (JUNIPER_CHAT_SOURCES)"
            for s, n in sorted(blind.items())]


def by_source(rows: list[dict]) -> dict[str, list[dict]]:
    """ALIAS_PAIRS_SQL rows -> minted pairs grouped by who minted them. Names and ids only: the statements
    and Juniper's message text stay out of the printout."""
    out: dict[str, list[dict]] = {}
    for m in minted_pairs(rows):
        out.setdefault(m["minted_by"], []).append(
            {k: m[k] for k in ("current", "former", "turn_id", "successor_id", "refused")})
    return out


# More than this share of traced turns without the pairs is a guard that keeps going dark.
UNAVAILABLE_MAX_SHARE = 0.1


def floor(pairs: int, rename_rows: int, turns: list[dict], latest: str = "") -> list[str]:
    """The failures, in plain words. Empty list: the check is alive (or not deployed yet)."""
    out: list[str] = []
    if rename_rows and not pairs:
        out.append(f"{rename_rows} rename-pass rows exist but the pairs query finds none: the guard is idle")
    by = {str(t.get("status")): int(t.get("turns") or 0) for t in turns}
    total = sum(by.values())
    if pairs and by.get("empty"):
        out.append(f"{by['empty']} turns traced status empty while {pairs} pairs exist")
    if latest == "unavailable":
        out.append("the newest traced turn could not read the pairs")
    if total and by.get("unavailable", 0) > UNAVAILABLE_MAX_SHARE * total:
        out.append(f"{by['unavailable']} of {total} traced turns could not read the pairs")
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=int, default=7)
    args = ap.parse_args(argv)
    q = queries(args.days)
    rename_rows = int(read(q["rename_rows"]) or 0)
    chat_unreadable = False
    try:
        pair_rows = json.loads(read(q["pair_rows"]) or "[]")
    except RuntimeError as exc:
        if "episode_memory_evidence" not in str(exc):
            raise
        # The grant is not applied: the governor reads operator pairs only (name_aliases._load_sync); so do we.
        chat_unreadable = True
        pair_rows = json.loads(read(q["operator_pair_rows"]) or "[]")
    # The rules the readers load, after the minter and person checks, not the SQL row count: a refused
    # chat successor is a row but not a pair (review of PR for issue #4705).
    pairs = len(aliases_from_rows(pair_rows))
    turns, folds = json.loads(read(q["turns"]) or "[]"), json.loads(read(q["folds"]) or "[]")
    latest = read(q["latest"])
    minted = by_source(pair_rows)
    typed = json.loads(read(q["typed_sources"]) or "{}")
    print(json.dumps({"days": args.days, "pairs": pairs, "rename_rows": rename_rows, "latest": latest,
                      "minted": minted, "typed_sources_45d": typed, "turns": turns, "folds": folds}, indent=2))
    if not turns:
        print("no traced turn yet: the governor change is not deployed, or no turn ran in the window")
    bad = floor(pairs, rename_rows, turns, latest) + source_floor(typed)
    if chat_unreadable:
        bad.append("orion_readonly cannot read episode_memory_evidence: chat-minted renames are dark "
                   "(apply scripts/sql/2026-12-09_grant_orion_readonly_episode_memory_evidence.sql)")
    for line in bad:
        print(f"FLOOR: {line}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
