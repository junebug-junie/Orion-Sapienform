#!/usr/bin/env python3
"""Freeze Orion's voice baseline before any rate has reached them. Read-only; writes numbers only.

Orion on PR #4325, round 2:
- Q6: a reply rate measured AFTER Orion is shown "', not X' appears in N% of my replies" can move
  because their voice drifts or because they react to the number. This snapshot is taken while no
  number has ever reached them: ``lived.voice`` is not seeded, the readout is not deployed, and
  Juniper's spot check is pending, so no habit clears. Patch 4 compares its pre-note baseline with
  this snapshot on the SAME model (``drift_before_note``) and its blocks with the pre-note baseline
  (the reaction). Different models are never compared.
- Q5: the gap between the definition (a one-word head like "No, not yet." is no) and the detector
  (it counts it) is measured here by ONE frozen rule (``one_word_head_only``) on the readout's own
  population. It is an upper bound: it also counts real one-word contrasts ("Recent, not present.").

The window and the population are fixed in code (``WINDOW``; ``voice_habits.in_population``;
newest copy per correlation_id; served model from the highest-seq finalize sighting). The output,
``orion/personality/voice_baseline_frozen.json``, is committed and never overwritten:

    ORION_READONLY_PG_DSN=... python scripts/analysis/freeze_voice_baseline.py          # writes once
    ORION_READONLY_PG_DSN=... python scripts/analysis/freeze_voice_baseline.py --verify # recompute, compare
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from orion.personality import tone_dials as td  # noqa: E402
from orion.personality.voice_habits import (  # noqa: E402
    HABITS_BY_NAME,
    VOICE_SOURCE,
    in_population,
    measure_voice_habits,
)

WINDOW = ("2026-11-05T00:00:00+00:00", "2026-12-03T00:00:00+00:00")  # 28 days; no rate shown yet
OUT = _REPO / "orion" / "personality" / "voice_baseline_frozen.json"
SYNTHETIC_MODEL = "<synthetic>"

SQL = """
SELECT h.correlation_id, h.created_at, h.source, h.response, m.served_model
FROM chat_history_log h
LEFT JOIN LATERAL (
  SELECT s.raw->>'fcc_served_model' AS served_model
  FROM cockpit_turn_sighting s
  WHERE s.correlation_id = h.correlation_id
    AND CASE WHEN s.stage = 'finalize' THEN s.raw->>'fcc_served_model' IS NOT NULL ELSE false END
  ORDER BY s.seq DESC
  LIMIT 1
) m ON true
WHERE h.source = %s AND h.created_at >= %s AND h.created_at < %s
ORDER BY h.created_at DESC
"""

_SENTENCE_START_RE = re.compile(r"[.!?][\"')\]”’*_]*\s+")
_WORD_RE = re.compile(r"[\w'’-]+")


def one_word_head_only(reply: str) -> bool:
    """True when the reply's ", not X" frames ALL have a one-word head: the text from the start of
    the sentence (or line) to the comma or dash is a single word, as in "No, not yet." or
    "Recent, not present." The text is shaped exactly as tone_dials shapes it before counting.
    Frozen rule for Orion's #4325 Q5; do not tune it to move the number."""
    text = (reply or "").replace(td.CUT_SHORT_MARKER, "")
    body = td._strip_code(text.replace("\r\n", "\n").replace("\r", "\n")).replace("’", "'")
    body = td._URL_RE.sub("link", body)
    heads = []
    for line in body.split("\n"):
        content = td._HEADING_RE.sub("", td._LIST_RE.sub("", line)).strip()
        for m in td._CONTRAST_NOT_RE.finditer(content):
            starts = [s.end() for s in _SENTENCE_START_RE.finditer(content, 0, m.start())]
            head = content[(starts[-1] if starts else 0):m.start()]
            heads.append(len(_WORD_RE.findall(head)))
    return bool(heads) and all(n == 1 for n in heads)


def snapshot(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Per served model, over the readout population: n, hits, one-word-head-only, words and
    questions per reply. Newest copy of a correlation_id wins. Numbers only. Pure."""
    seen: set = set()
    per: Dict[str, Dict[str, Any]] = {}
    left_out = {"no_model": 0, "synthetic": 0}
    ordered = sorted(rows, key=lambda r: _utc(r["created_at"]), reverse=True)
    for r in ordered:
        cid = str(r.get("correlation_id") or "")
        if cid and cid in seen:
            continue
        seen.add(cid)
        response = str(r.get("response") or "")
        if not in_population(r.get("source"), response):
            continue
        model = (r.get("served_model") or "").strip()
        if not model:
            left_out["no_model"] += 1
            continue
        if model == SYNTHETIC_MODEL:
            left_out["synthetic"] += 1
            continue
        habits = measure_voice_habits(response)
        if habits is None:
            continue
        m = per.setdefault(model, {"n": 0, "contrast_not": 0, "one_word_head_only": 0, "words": 0, "questions": 0})
        m["n"] += 1
        m["contrast_not"] += int(habits["contrast_not"])
        m["one_word_head_only"] += int(habits["contrast_not"] and one_word_head_only(response))
        m["words"] += habits.word_count
        m["questions"] += habits.question_count
    models = {}
    for model, m in sorted(per.items()):
        n = m["n"]
        models[model] = {
            "n": n,
            "contrast_not": m["contrast_not"],
            "contrast_not_share": round(m["contrast_not"] / n, 4),
            "one_word_head_only": m["one_word_head_only"],
            "words_per_reply": round(m["words"] / n, 2),
            "questions_per_reply": round(m["questions"] / n, 3),
        }
    return {"models": models, "left_out": left_out}


def _utc(value: Any) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def build_record(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    return {
        "window": {"since": WINDOW[0], "until": WINDOW[1]},
        "population": f"source={VOICE_SOURCE}, length(response) > 200, newest copy per correlation_id, "
                      "served model from the highest-seq finalize sighting",
        "detector_fingerprint": HABITS_BY_NAME["contrast_not"].fingerprint,
        "shown_to_orion_before": False,
        # Prompt channel only. Orion read this number in PR #4325's report and thread (2026-12-03).
        "shown_to_orion_scope": "prompt channel only",
        **snapshot(rows),
    }


def _read(dsn: str) -> list:
    from orion.db_readonly import open_readonly_connection

    conn = open_readonly_connection(dsn, connect_timeout=10, statement_timeout_ms=300_000)
    if conn is None:
        raise SystemExit("UNKNOWN: could not open a confirmed read-only DB session")
    try:
        with conn.cursor() as cur:
            cur.execute(SQL, (VOICE_SOURCE, WINDOW[0], WINDOW[1]))
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]
    finally:
        conn.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verify", action="store_true", help="recompute and compare with the committed file")
    args = ap.parse_args(argv)
    from orion.db_readonly import READONLY_DSN_ENV, readonly_dsn

    dsn = readonly_dsn()
    if not dsn:
        raise SystemExit(f"refused: set {READONLY_DSN_ENV} (role orion_readonly)")
    fresh = build_record(_read(dsn))
    if args.verify:
        committed = json.loads(OUT.read_text(encoding="utf-8"))
        same = {k: committed.get(k) for k in ("models", "left_out")} == {k: fresh[k] for k in ("models", "left_out")}
        print("verify:", "same" if same else "DIFFERENT")
        return 0 if same else 1
    if OUT.exists():
        raise SystemExit(f"refused: {OUT.name} is frozen; use --verify")
    OUT.write_text(json.dumps({**fresh, "frozen_at": datetime.now(timezone.utc).isoformat()}, indent=2,
                              sort_keys=True) + "\n", encoding="utf-8")
    for model, m in fresh["models"].items():
        print(f"{model}: n={m['n']} contrast_not={m['contrast_not']} ({m['contrast_not_share']:.1%}) "
              f"one_word_head_only={m['one_word_head_only']}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
