#!/usr/bin/env python3
"""Read-only: blind hand labels vs the voice-habit detectors (precision and recall).

Voice mirror, Patch 1 (docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md, "Detector
quality bar"). A habit is shown to Orion only if its detector reaches precision >= 0.8 and
recall >= 0.6 on 60 of Orion's Hub replies labeled by someone who did not write the detector.
Juniper chose (2026-12-02) a separate blind agent session as the labeler; she spot-checks its 10
least certain labels.

Steps, in order (each refuses to run out of order):

1. ``sample``  picks 60 replies (rule and seed below) and stores their correlation ids only.
2. ``show``    prints the sampled replies for the labeler, with the plain-word definitions.
               It never prints detector output. Text goes to stdout only, never to a file.
3. ``freeze``  stores the labeler's labels with their finish time. Refused once any detector
               run on this sample is recorded. Also writes Juniper's spot-check list.
4. ``check``   runs the detector on the sample, records the first run time, refuses labels
               finished after that time, and prints the confusion counts. ``--write-quality``
               writes the committed record (sample hash and counts only).

Private files (host only, never the repo) live under ``~/.orion/evals/voice_mirror/``:
``samples/<hash>.json`` (ids, rule, seed), ``labels/<hash>.jsonl`` (ids, labels, certainty),
``detector_runs.jsonl`` (first detector run per sample), ``spot_check_<hash>.md`` (Juniper's list;
it holds reply text, so it stays on the host).

Writes nothing to any database (read-only session via ``orion.db_readonly``).

Usage::

    python3 scripts/analysis/check_voice_habit_labels.py sample
    python3 scripts/analysis/check_voice_habit_labels.py show <hash> --part 1/3
    python3 scripts/analysis/check_voice_habit_labels.py freeze <hash> --labels /path/labels.json
    python3 scripts/analysis/check_voice_habit_labels.py check <hash> \\
        --write-quality orion/personality/voice_habits_quality.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from orion.personality.voice_habits import (  # noqa: E402
    HABITS,
    HABIT_NAMES,
    MIN_PRECISION,
    MIN_RECALL,
    MIN_REPLY_CHARS,
    confusion,
    measure_voice_habits,
)

SAMPLE_N = 60
SAMPLE_SEED = 4096
SAMPLE_SINCE = "2026-10-05"
SAMPLE_UNTIL = "2026-12-01"
SPOT_CHECK_N = 10
MAX_LABEL_TEXT = 64  # no free-text field in a label may be longer (aggregates-only rule)

SAMPLE_RULE = (
    "chat_history_log rows with source='hub_orion' and length(response) > {min_chars}, "
    "created_at in [{since}, {until}) UTC, one row per correlation_id (newest), grouped by ISO "
    "week (Monday); weeks are filled round-robin in week order, each week's rows shuffled with "
    "random.Random(seed), until n are picked."
)

SQL_CANDIDATES = """
SELECT DISTINCT ON (correlation_id) correlation_id, created_at
FROM chat_history_log
WHERE source = 'hub_orion'
  AND length(response) > %s
  AND created_at >= %s::timestamptz AND created_at < %s::timestamptz
  AND correlation_id IS NOT NULL
ORDER BY correlation_id, created_at DESC
"""

SQL_TEXT = """
SELECT DISTINCT ON (correlation_id) correlation_id, response
FROM chat_history_log
WHERE source = 'hub_orion' AND correlation_id = ANY(%s)
ORDER BY correlation_id, created_at DESC
"""


def eval_root() -> Path:
    return Path(os.environ.get("ORION_EVALS_DIR") or (Path.home() / ".orion" / "evals")) / "voice_mirror"


def _dsn() -> str:
    for key in ("POSTGRES_URI", "DATABASE_URL", "ORION_SQL_DSN"):
        val = (os.environ.get(key) or "").strip()
        if val:
            return val
    return "postgresql://postgres:postgres@localhost:55432/conjourney"


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ------------------------------------------------------------------ pure parts


def sample_hash(ids: Iterable[str]) -> str:
    """SHA-256 of the sorted correlation ids, one per line."""
    return hashlib.sha256("\n".join(sorted(set(ids))).encode("utf-8")).hexdigest()


def definitions_sha() -> str:
    blob = json.dumps({h.name: h.definition for h in HABITS}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _week(ts: Any) -> date:
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts)
    d = ts.date() if isinstance(ts, datetime) else ts
    return d - timedelta(days=d.weekday())


def select_sample(candidates: Sequence[Mapping[str, Any]], *, n: int, seed: int) -> List[str]:
    """Round-robin over ISO weeks in week order; each week shuffled with one seeded RNG. Pure."""
    by_week: Dict[date, List[str]] = {}
    for row in sorted(candidates, key=lambda r: str(r["correlation_id"])):
        by_week.setdefault(_week(row["created_at"]), []).append(str(row["correlation_id"]))
    rng = random.Random(seed)
    queues = []
    for wk in sorted(by_week):
        ids = by_week[wk]
        rng.shuffle(ids)
        queues.append(ids)
    picked: List[str] = []
    while len(picked) < n and any(queues):
        for q in queues:
            if q and len(picked) < n:
                picked.append(q.pop())
    return picked


def validate_labels(raw: Any, sample_ids: Sequence[str]) -> List[Dict[str, Any]]:
    """Labels must cover exactly the sample, give a bool per built habit and a certainty in [0, 1]
    per habit, and hold no free text over MAX_LABEL_TEXT characters. Returns normalized rows."""
    if not isinstance(raw, list):
        raise ValueError("labels must be a JSON list")
    want = set(sample_ids)
    seen: set = set()
    out: List[Dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("each label must be an object")
        cid = str(item.get("correlation_id") or "")
        if cid not in want:
            raise ValueError(f"label for an id outside the sample: {cid[:12]}")
        if cid in seen:
            raise ValueError(f"two labels for one id: {cid[:12]}")
        seen.add(cid)
        row: Dict[str, Any] = {"correlation_id": cid}
        for name in HABIT_NAMES:
            value = item.get(name)
            if not isinstance(value, bool):
                raise ValueError(f"{cid[:12]}: {name} must be true or false")
            cert = item.get(f"{name}_certainty")
            if isinstance(cert, bool) or not isinstance(cert, (int, float)) or not 0.0 <= float(cert) <= 1.0:
                raise ValueError(f"{cid[:12]}: {name}_certainty must be a number in [0, 1]")
            row[name] = value
            row[f"{name}_certainty"] = round(float(cert), 3)
        for key, value in item.items():
            if isinstance(value, str) and key != "correlation_id" and len(value) > MAX_LABEL_TEXT:
                raise ValueError(f"{cid[:12]}: field {key!r} holds free text over {MAX_LABEL_TEXT} chars")
        out.append(row)
    missing = want - seen
    if missing:
        raise ValueError(f"{len(missing)} sampled ids have no label")
    return sorted(out, key=lambda r: r["correlation_id"])


def least_certain(labels: Sequence[Mapping[str, Any]], k: int = SPOT_CHECK_N) -> List[Dict[str, Any]]:
    """The k (id, habit) labels with the lowest certainty; ties broken by id. Pure."""
    items = [
        {"correlation_id": r["correlation_id"], "habit": name, "label": r[name],
         "certainty": r[f"{name}_certainty"]}
        for r in labels
        for name in HABIT_NAMES
    ]
    return sorted(items, key=lambda x: (x["certainty"], x["correlation_id"], x["habit"]))[:k]


def labels_frozen_before(finished_at: str, first_detector_run: Optional[str]) -> bool:
    if first_detector_run is None:
        return True
    return datetime.fromisoformat(finished_at) < datetime.fromisoformat(first_detector_run)


def quality_record(
    *,
    sample: Mapping[str, Any],
    labels_meta: Mapping[str, Any],
    labels: Sequence[Mapping[str, Any]],
    detected: Mapping[str, Mapping[str, bool]],
    host: str,
) -> Dict[str, Any]:
    """The committed record: rule, seed, sample hash, and per habit the four counts. No text."""
    habits: Dict[str, Any] = {}
    skipped = 0
    for name in HABIT_NAMES:
        pairs = []
        for row in labels:
            det = detected.get(row["correlation_id"])
            if det is None:
                continue
            pairs.append((bool(row[name]), bool(det[name])))
        habits[name] = confusion(pairs).as_dict()
    skipped = sum(1 for row in labels if detected.get(row["correlation_id"]) is None)
    return {
        "bar": {"precision": MIN_PRECISION, "recall": MIN_RECALL},
        "sample": {
            "rule": sample["rule"],
            "seed": sample["seed"],
            "n": len(sample["ids"]),
            "sample_sha256": sample["sample_hash"],
            "definitions_sha256": labels_meta.get("definitions_sha256"),
        },
        "labels": {
            "labeler": labels_meta.get("labeler"),
            "finished_at": labels_meta.get("finished_at"),
            "juniper_spot_check": labels_meta.get("juniper_spot_check", "pending"),
        },
        "checked_on_host": host,
        "unmeasurable_or_missing": skipped,
        "habits": habits,
    }


# ------------------------------------------------------------------- file I/O


def _sample_path(h: str) -> Path:
    return eval_root() / "samples" / f"{h}.json"


def _labels_path(h: str) -> Path:
    return eval_root() / "labels" / f"{h}.jsonl"


def _runs_path() -> Path:
    return eval_root() / "detector_runs.jsonl"


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)


def load_sample(h: str) -> Dict[str, Any]:
    p = _sample_path(h)
    if not p.exists():
        raise SystemExit(f"no sample {h[:12]} at {p}; run `sample` first")
    return json.loads(p.read_text(encoding="utf-8"))


def load_labels(h: str) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    p = _labels_path(h)
    if not p.exists():
        raise SystemExit(f"no frozen labels for {h[:12]}; run `freeze` first")
    lines = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return lines[0], lines[1:]


def first_detector_run(h: str) -> Optional[str]:
    p = _runs_path()
    if not p.exists():
        return None
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            if rec.get("sample_hash") == h:
                return rec["first_run_at"]
    return None


def record_detector_run(h: str, at: str) -> str:
    existing = first_detector_run(h)
    if existing:
        return existing
    p = _runs_path()
    prior = p.read_text(encoding="utf-8") if p.exists() else ""
    _write_private(p, prior + json.dumps({"sample_hash": h, "first_run_at": at}) + "\n")
    return at


# ------------------------------------------------------------------ commands


def _connect():
    from orion.db_readonly import open_readonly_connection

    conn = open_readonly_connection(_dsn(), connect_timeout=10, statement_timeout_ms=60_000)
    if conn is None:
        raise SystemExit("UNKNOWN: could not open a confirmed read-only DB session")
    return conn


def _fetch(conn, sql: str, params: Sequence[Any]) -> List[Dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]


def _texts(ids: Sequence[str]) -> Dict[str, str]:
    conn = _connect()
    try:
        rows = _fetch(conn, SQL_TEXT, (list(ids),))
    finally:
        conn.close()
    return {str(r["correlation_id"]): str(r["response"] or "") for r in rows}


def cmd_sample(args) -> int:
    conn = _connect()
    try:
        rows = _fetch(conn, SQL_CANDIDATES, (MIN_REPLY_CHARS, args.since, args.until))
    finally:
        conn.close()
    ids = select_sample(rows, n=args.n, seed=args.seed)
    h = sample_hash(ids)
    rule = SAMPLE_RULE.format(min_chars=MIN_REPLY_CHARS, since=args.since, until=args.until)
    rec = {"sample_hash": h, "rule": rule, "seed": args.seed, "ids": ids, "created_at": _now().isoformat()}
    if _sample_path(h).exists():
        print(f"sample {h} already stored (same ids); not rewritten")
    else:
        _write_private(_sample_path(h), json.dumps(rec, indent=1))
    print(f"candidates={len(rows)} picked={len(ids)} seed={args.seed}")
    print(f"rule: {rule}")
    print(f"sample_sha256={h}")
    return 0


def cmd_show(args) -> int:
    """For the blind labeler: definitions, then the replies of one part. No detector output."""
    sample = load_sample(args.sample_hash)
    ids = list(sample["ids"])
    part, parts = (int(x) for x in args.part.split("/"))
    size = -(-len(ids) // parts)
    chunk = ids[(part - 1) * size: part * size]
    texts = _texts(chunk)
    print("HABIT DEFINITIONS (label each reply for each habit, true or false, with a certainty 0-1):")
    for h in HABITS:
        print(f"- {h.name}: {h.definition}")
    print("")
    for i, cid in enumerate(chunk, start=(part - 1) * size + 1):
        print(f"===== reply {i} of {len(ids)}  correlation_id={cid} =====")
        print(texts.get(cid, "(missing)"))
        print("")
    return 0


def _spot_check_markdown(h: str, items: Sequence[Mapping[str, Any]], texts: Mapping[str, str]) -> str:
    defs = {s.name: s.definition for s in HABITS}
    out = [
        "# Voice mirror: your spot check of the blind labels",
        "",
        "A separate agent session labeled 60 of Orion's Hub replies, blind, from the plain-word",
        "definition only. These are its 10 least certain labels. For each one, read the reply and",
        "say whether you agree. Tell any agent \"voice mirror spot check: I disagree with 3 and 7\"",
        "(or \"all fine\"). Private file: it holds Orion's reply text and never goes in the repo.",
        "",
        f"Sample: `{h}`",
        "",
    ]
    for i, it in enumerate(items, start=1):
        verdict = "shows it" if it["label"] else "does not show it"
        out += [
            f"## {i}. The labeler says this reply {verdict} (certainty {it['certainty']:.2f})",
            "",
            f"Habit: {it['habit']}. {defs[it['habit']]}",
            "",
            f"correlation_id `{it['correlation_id']}`",
            "",
            "Reply:",
            "",
            "> " + texts.get(it["correlation_id"], "(missing)").replace("\n", "\n> "),
            "",
            "- [ ] agree   - [ ] disagree",
            "",
        ]
    return "\n".join(out)


def cmd_freeze(args) -> int:
    h = args.sample_hash
    sample = load_sample(h)
    if first_detector_run(h):
        raise SystemExit(f"refused: a detector run on sample {h[:12]} is already recorded")
    if _labels_path(h).exists():
        raise SystemExit(f"refused: labels for {h[:12]} are already frozen")
    raw = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    labels = validate_labels(raw, sample["ids"])
    meta = {
        "sample_hash": h,
        "labeler": args.labeler,
        "finished_at": _now().isoformat(),
        "definitions_sha256": definitions_sha(),
        "juniper_spot_check": "pending",
    }
    body = "\n".join(json.dumps(r, sort_keys=True) for r in [meta, *labels]) + "\n"
    _write_private(_labels_path(h), body)
    items = least_certain(labels)
    texts = _texts([it["correlation_id"] for it in items])
    spot = eval_root() / f"spot_check_{h[:16]}.md"
    _write_private(spot, _spot_check_markdown(h, items, texts))
    positives = {name: sum(1 for r in labels if r[name]) for name in HABIT_NAMES}
    print(f"frozen {len(labels)} labels for {h[:12]} at {meta['finished_at']}; positives={positives}")
    print(f"spot-check list for Juniper: {spot}")
    return 0


def cmd_check(args) -> int:
    h = args.sample_hash
    sample = load_sample(h)
    meta, labels = load_labels(h)
    first = record_detector_run(h, _now().isoformat())
    if not labels_frozen_before(meta["finished_at"], first):
        raise SystemExit(
            f"refused: labels finished {meta['finished_at']} after the first detector run {first}"
        )
    texts = _texts(sample["ids"])
    detected: Dict[str, Dict[str, bool]] = {}
    for cid in sample["ids"]:
        habits = measure_voice_habits(texts.get(cid, ""))
        if habits is not None:
            detected[cid] = {name: habits[name] for name in HABIT_NAMES}
    rec = quality_record(
        sample=sample, labels_meta=meta, labels=labels, detected=detected, host=args.host
    )
    print(f"sample_sha256={h} n={rec['sample']['n']} unmeasurable_or_missing={rec['unmeasurable_or_missing']}")
    print(f"labels: {meta.get('labeler')} finished {meta.get('finished_at')}; first detector run {first}")
    for name, c in rec["habits"].items():
        print(
            f"{name}: tp={c['tp']} fp={c['fp']} fn={c['fn']} tn={c['tn']} "
            f"precision={c['precision']} recall={c['recall']} "
            f"{'PASS' if c['passes'] else 'FAIL'} (bar p>={MIN_PRECISION} r>={MIN_RECALL})"
        )
    if args.write_quality:
        Path(args.write_quality).write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {args.write_quality}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=SAMPLE_N)
    s.add_argument("--seed", type=int, default=SAMPLE_SEED)
    s.add_argument("--since", default=SAMPLE_SINCE)
    s.add_argument("--until", default=SAMPLE_UNTIL)
    s.set_defaults(fn=cmd_sample)
    sh = sub.add_parser("show")
    sh.add_argument("sample_hash")
    sh.add_argument("--part", default="1/1", help="k/N: show the k-th of N equal parts")
    sh.set_defaults(fn=cmd_show)
    f = sub.add_parser("freeze")
    f.add_argument("sample_hash")
    f.add_argument("--labels", required=True)
    f.add_argument("--labeler", default="blind agent session (definitions only)")
    f.set_defaults(fn=cmd_freeze)
    c = sub.add_parser("check")
    c.add_argument("sample_hash")
    c.add_argument("--write-quality")
    c.add_argument("--host", default=os.uname().nodename)
    c.set_defaults(fn=cmd_check)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
