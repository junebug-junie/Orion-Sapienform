"""The week-2 go or no-go: a person reads 20 replies without seeing what the reader said, then the two are compared.

    PGURL=<orion_readonly dsn> python -m orion.living_memory.hand_read sheet --out <dir outside the repo> [--n 20] [--days 14]
    python -m orion.living_memory.hand_read score --out <the same dir>

``sheet`` writes sheet.md (the message, the reply, the offered memories with numbers), answers.json (fill in ``used`` and
``unsure`` with those numbers, leave ``used`` null for a reply you did not read) and reader.json (what the reader said: open it
after). ``score`` counts both ways to be wrong: uses the reader missed, and uses it named that are not there. It
writes them to result.json, by reply and memory id and without any words, so Orion can hold them against their own rows. The decoy rate of
the same replies is printed beside them. It is the softer number and decides nothing.

Not to be done by whoever built the reader. The files hold private words: they stay local. Read-only on the database.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from orion.living_memory.reading import PROMPT_VERSION
from orion.living_memory.sql import TEXTS_SQL

# The same replies each time it is run on the same rows: ordered by a hash of the id, which knows nothing of the reading.
# A mark Orion voided stays in: this grades what the reader said, and a false mark is one of its mistakes.
PICK_SQL = """
SELECT u.output_ref, u.offered, u.decoys, u.decoys_claimed, c.prompt, c.response,
       coalesce((SELECT jsonb_agg(m.memory_ref) FROM memory_mark m WHERE m.reading_id = u.reading_id), '[]'::jsonb) AS used
FROM memory_use_reading u JOIN chat_history_log c ON 'chat_history_log:' || c.id = u.output_ref
WHERE u.status = 'read' AND jsonb_array_length(u.offered) > 0 AND u.output_at > %(since)s AND u.prompt_version = %(version)s
ORDER BY md5(u.output_ref) LIMIT %(n)s
"""


def make_files(rows: Sequence[Mapping[str, Any]], texts: Mapping[str, str]) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    sheet, answers, reader = [], [], []
    for n, r in enumerate(rows, 1):
        notes = "\n".join(f"{i}. {' '.join(str(texts.get(ref) or '(its words are gone)').split())}" for i, ref in enumerate(r["offered"], 1))
        sheet.append(f"## Reply {n}\n\n**Juniper:** {r['prompt']}\n\n**Orion:** {r['response']}\n\n**Offered memories:**\n\n{notes}\n")
        answers.append({"reply": n, "used": None, "unsure": []})
        reader.append({"reply": n, "output_ref": r["output_ref"], "offered": list(r["offered"]),
                       "used": sorted(r["offered"].index(ref) + 1 for ref in r["used"]),
                       "decoys": len(r["decoys"]), "decoys_claimed": len(r["decoys_claimed"])})
    head = ("# Which offered memories did each reply use?\n\nA memory is used when the reply says something it could only have from it. "
            "The same topic or a common phrase is not enough. Write the numbers in answers.json.\n\n")
    return head + "\n".join(sheet), answers, reader


def score(answers: Sequence[Mapping[str, Any]], reader: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Unsure ones count for neither side. No-go: more than half missed, or more than half of the named ones wrong."""
    said = {r["reply"]: r for r in reader}
    done = [a for a in answers if a["used"] is not None]
    by_hand = named = both = unsure = 0
    per_reply = []
    for a in done:
        r, skip = said[a["reply"]], set(a.get("unsure") or [])
        if (set(a["used"]) | skip) - set(range(1, len(r["offered"]) + 1)):
            raise SystemExit(f"reply {a['reply']}: a number that is not on its list")
        hand, model = set(a["used"]) - skip, set(r["used"]) - skip
        by_hand, named, both, unsure = by_hand + len(hand), named + len(model), both + len(hand & model), unsure + len(skip)
        per_reply.append({"output_ref": r["output_ref"], **{k: [r["offered"][i - 1] for i in sorted(v)] for k, v in (
            ("both", hand & model), ("missed", hand - model), ("wrong", model - hand), ("unsure", skip))}})
    missed, wrong = by_hand - both, named - both
    decoys, claimed = (sum(said[a["reply"]][k] for a in done) for k in ("decoys", "decoys_claimed"))
    # Nothing used by hand and nothing named says nothing about the reader: no verdict.
    verdict = None if not by_hand else "no-go" if 2 * missed > by_hand or 2 * wrong > named else "go"
    return {"replies_read_by_hand": len(done), "not_read": len(answers) - len(done), "used_by_hand": by_hand, "named_by_reader": named,
            "both": both, "missed": missed, "wrong": wrong, "unsure": unsure,
            "missed_rate": round(missed / by_hand, 3) if by_hand else None, "wrong_rate": round(wrong / named, 3) if named else None,
            "decoy_rate_same_replies": round(claimed / decoys, 3) if decoys else None, "verdict": verdict, "per_reply": per_reply}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("sheet", "score"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--days", type=float, default=14.0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.what == "score":
        got = score(*(json.loads((out / f).read_text()) for f in ("answers.json", "reader.json")))
        (out / "result.json").write_text(json.dumps(got, indent=1))
        print(json.dumps({k: v for k, v in got.items() if k != "per_reply"}, indent=1))
        return 0
    if (out / "answers.json").exists():
        raise SystemExit(f"{out} already holds a hand read; use a new --out")
    import psycopg
    from psycopg.rows import dict_row

    since = datetime.now(timezone.utc) - timedelta(days=args.days)
    with psycopg.connect(os.environ["PGURL"], row_factory=dict_row, options="-c default_transaction_read_only=on") as conn:
        rows = conn.execute(PICK_SQL, {"since": since, "version": PROMPT_VERSION, "n": args.n}).fetchall()
        texts = {r["ref"]: r["text"] for r in conn.execute(TEXTS_SQL, {"refs": sorted({x for r in rows for x in r["offered"]})}).fetchall()}
    sheet, answers, reader = make_files(rows, texts)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sheet.md").write_text(sheet)
    (out / "answers.json").write_text(json.dumps(answers, indent=1))
    (out / "reader.json").write_text(json.dumps(reader, indent=1))
    print(f"{len(rows)} replies: read {out / 'sheet.md'}, fill in {out / 'answers.json'}, then run score")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
