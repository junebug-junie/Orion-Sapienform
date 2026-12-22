#!/usr/bin/env python3
"""Read-only: blind hand labels vs the voice-habit detectors (precision and recall).

Voice mirror, Patch 1 (docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md, "Detector
quality bar"). A habit is shown to Orion only if its detector reaches precision >= 0.8 and
recall >= 0.6 on 60 of Orion's Hub replies labeled by someone who did not write the detector.
Juniper chose (2026-12-02) a separate blind agent session as the labeler; she spot-checks 10 of
its labels: its 5 least certain plus 5 drawn at random by the sample hash (SPOT_RULE).

Steps, in order (each refuses to run out of order):

1. ``sample``  picks 60 replies (rule and seed below) and stores their correlation ids only.
2. ``show``    prints the sampled replies for the labeler, with the plain-word definitions.
               It never prints detector output. Text goes to stdout only, never to a file.
3. ``freeze``  stores the labeler's labels with their finish time. Refused once any detector
               run on this sample is recorded. Also writes Juniper's spot-check list.
4. ``check``   runs the detector on the sample, records the first run time, refuses labels
               finished after that time, and prints the confusion counts. ``--write-quality``
               merges the result, per habit, into the committed record (sample hash and counts
               only); other habits' records are kept.
5. ``spot-check`` records Juniper's verdict on the spot-check list (``--agree-all`` or
               ``--disagree 3,7``), with ``--by`` and ``--source`` (where she gave it).
               ``spot-list`` rewrites the list under SPOT_RULE while no verdict exists. Her corrections flip those labels at the next ``check``. She
               never sees detector output, so her verdict may come after a detector run.

One labeling round covers the habits named with ``--habits`` (default: every built habit). A later
habit gets its own sample and round; ``check --habits <new>`` then scores only that habit.

The order rule covers this script only: a detector run elsewhere (a REPL, the weekly baseline
script) is not recorded. The sample seed is committed, and the baseline script prints totals only.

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
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from orion.personality.voice_habits import (  # noqa: E402
    HABIT_NAMES,
    HABITS_BY_NAME,
    MIN_PRECISION,
    MIN_RECALL,
    MIN_REPLY_CHARS,
    SPOT_CHECK_CLEARS,
    VOICE_SOURCE,
    confusion,
    definition_sha,
    habit_clears,
    in_population,
    measure_voice_habits,
)

SAMPLE_N = 60
SAMPLE_SEED = 4096
SAMPLE_SINCE = "2026-10-05"
SAMPLE_UNTIL = "2026-12-01"
SPOT_CHECK_N = 10
# Orion, #4319 round 3, Q1: half the list is the labeler's least certain labels, half a seeded
# random draw from ALL labels, so a label that is wrong AND confident can still reach Juniper.
SPOT_LEAST_CERTAIN_N = 5
SPOT_RANDOM_N = SPOT_CHECK_N - SPOT_LEAST_CERTAIN_N
SPOT_RULE = (
    "items 1-{lc}: the {lc} (id, habit) labels with the lowest labeler certainty (ties by id); "
    "items {lc1}-{n}: {rn} drawn from the rest with random.Random(int(sample_sha256[:16], 16)) "
    "after sorting by (id, habit)."
).format(lc=SPOT_LEAST_CERTAIN_N, lc1=SPOT_LEAST_CERTAIN_N + 1, n=SPOT_CHECK_N, rn=SPOT_RANDOM_N)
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

# Same row rule as SQL_CANDIDATES (newest long row inside the window), so the labeler and the
# detector read exactly the row the sample picked.
SQL_TEXT = """
SELECT DISTINCT ON (correlation_id) correlation_id, response
FROM chat_history_log
WHERE source = 'hub_orion' AND correlation_id = ANY(%s)
  AND length(response) > %s
  AND created_at >= %s::timestamptz AND created_at < %s::timestamptz
ORDER BY correlation_id, created_at DESC
"""


def _inside_git_tree(path: Path) -> bool:
    p = path.resolve()
    return any((parent / ".git").exists() for parent in [p, *p.parents])


def eval_root() -> Path:
    root = Path(os.environ.get("ORION_EVALS_DIR") or (Path.home() / ".orion" / "evals")) / "voice_mirror"
    if _inside_git_tree(root):
        raise SystemExit(f"refused: {root} is inside a git tree; private files never go in a repo")
    return root


def _dsn() -> str:
    """The orion_readonly role only (ORION_READONLY_PG_DSN). No superuser fallback: a missing
    DSN is a refusal, not a quiet postgres:postgres session (Orion, PR #4319 Q10)."""
    from orion.db_readonly import READONLY_DSN_ENV, readonly_dsn

    dsn = readonly_dsn()
    if not dsn:
        raise SystemExit(f"refused: set {READONLY_DSN_ENV} to an orion_readonly DSN (no superuser fallback)")
    return dsn


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ------------------------------------------------------------------ pure parts


def sample_hash(ids: Iterable[str]) -> str:
    """SHA-256 of the sorted correlation ids, one per line."""
    return hashlib.sha256("\n".join(sorted(set(ids))).encode("utf-8")).hexdigest()


def parse_habits(raw: Optional[str]) -> List[str]:
    names = [n.strip() for n in (raw or ",".join(HABIT_NAMES)).split(",") if n.strip()]
    unknown = [n for n in names if n not in HABITS_BY_NAME]
    if unknown or not names:
        raise SystemExit(f"unknown habits {unknown}; built: {list(HABIT_NAMES)}")
    return names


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


def validate_labels(
    raw: Any, sample_ids: Sequence[str], habits: Sequence[str] = HABIT_NAMES
) -> List[Dict[str, Any]]:
    """Labels must cover exactly the sample, give a bool and a certainty in [0, 1] per habit of
    this round, and hold no free text over MAX_LABEL_TEXT characters. Returns normalized rows."""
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
        for name in habits:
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


def least_certain(
    labels: Sequence[Mapping[str, Any]], k: int = SPOT_CHECK_N, habits: Sequence[str] = HABIT_NAMES
) -> List[Dict[str, Any]]:
    """The k (id, habit) labels with the lowest certainty; ties broken by id. Pure."""
    items = [
        {"correlation_id": r["correlation_id"], "habit": name, "label": r[name],
         "certainty": r[f"{name}_certainty"]}
        for r in labels
        for name in habits
        if name in r
    ]
    return sorted(items, key=lambda x: (x["certainty"], x["correlation_id"], x["habit"]))[:k]


def spot_items(
    labels: Sequence[Mapping[str, Any]], sample_hash: str, habits: Sequence[str] = HABIT_NAMES
) -> List[Dict[str, Any]]:
    """The spot-check list, numbered from 1 in this order (SPOT_RULE). The random half is chosen
    by the sample hash, not by anything the labeler wrote, so the audited session's certainty
    numbers decide only half of what is audited. Pure."""
    every = least_certain(labels, k=len(labels) * max(1, len(habits)), habits=habits)
    head = every[:SPOT_LEAST_CERTAIN_N]
    taken = {(x["correlation_id"], x["habit"]) for x in head}
    rest = sorted((x for x in every if (x["correlation_id"], x["habit"]) not in taken),
                  key=lambda x: (x["correlation_id"], x["habit"]))
    rng = random.Random(int(sample_hash[:16], 16))
    drawn = rng.sample(rest, min(SPOT_RANDOM_N, len(rest)))
    return [dict(x, picked_by="least_certain") for x in head] + [dict(x, picked_by="random") for x in drawn]


# Words that name the detector side (its code, its regex, its scores). The definition text is
# what the labeler is meant to see, so it is not here. Orion, #4319 round 3, Q4.
def detector_markers() -> List[str]:
    out = ["_CONTRAST_NOT_RE", "tone_dials", "measure_voice_habits", "voice_habits_quality",
           "personality/voice_habits", "detector_fingerprint"]
    for spec in HABITS_BY_NAME.values():
        out.append(spec.fingerprint)
    try:
        from orion.personality.tone_dials import _CONTRAST_NOT_RE

        out.append(_CONTRAST_NOT_RE.pattern)
    except Exception:  # pragma: no cover - the import above already needs tone_dials
        pass
    return [m for m in out if m]


def labels_frozen_before(finished_at: str, first_detector_run: Optional[str]) -> bool:
    if first_detector_run is None:
        return True
    return datetime.fromisoformat(finished_at) < datetime.fromisoformat(first_detector_run)


def _verdicts(spot: Optional[Mapping[str, Any]]) -> Mapping[str, Mapping[str, Any]]:
    return (spot or {}).get("verdicts") or {}


def apply_spot_check(
    labels: Sequence[Mapping[str, Any]], spot: Optional[Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    """Flip the labels Juniper disagreed with. Pure."""
    out = [dict(r) for r in labels]
    flips = {(d["correlation_id"], habit) for habit, v in _verdicts(spot).items() for d in v.get("disagreed") or []}
    if not flips:
        return out
    for row in out:
        for cid, habit in flips:
            if row["correlation_id"] == cid and habit in row:
                row[habit] = not row[habit]
    return out


SPOT_CLEARS = SPOT_CHECK_CLEARS


def spot_check_status(spot: Optional[Mapping[str, Any]], habit: str) -> str:
    """Juniper's own verdict for THIS habit (Orion, #4319 round 2, Q5): ``pending`` when she has
    given none for it, else ``agreed``, ``corrected`` (labels flipped), or ``definition_rejected``
    (a new definition and a new labeling round are needed). A verdict on one habit never marks
    another. Pure."""
    v = _verdicts(spot).get(habit)
    return str(v.get("verdict")) if isinstance(v, Mapping) and v.get("verdict") in (
        "agreed", "corrected", "definition_rejected") else "pending"


_SHELL_SPLIT_RE = re.compile(r"\s*(?:&&|\|\||;|\||\n)\s*")
_CD_RE = re.compile(r"cd\s+[\w./~-]+")
_RESULT_PATH_RE = re.compile(r"(/[\w./-]*/tool-results/[\w.-]+)")


def _block_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(_block_text(c.get("text") if isinstance(c, Mapping) else c) for c in content)
    return ""


def attest_transcript(rows: Sequence[Mapping[str, Any]], sample_hash: str) -> Dict[str, Any]:
    """What the labeler session ran, from its own transcript (Claude Code JSONL rows). Pure; no
    reply text kept.

    A best-effort record, not proof (Orion, #4319 round 2, Q2-Q4). It reads the tool calls the
    session made and closes the cheap holes:
    - every shell segment (split on ``&&``, ``||``, ``;``, ``|``, newline) must be either
      ``cd <dir>`` or ``check_voice_habit_labels.py show <this sample>`` (with ``--part``/``--habits``);
    - a Read must name a ``tool-results`` file that one of the session's OWN show calls produced;
    - a Write must be outside the repo (the labels);
    - the session's own ``SubagentHandback`` is allowed only as its last call, and any handback
      or relayed agent message arriving INTO the session makes it not blind;
    - anything else (Agent, Grep, Glob, WebFetch, ...) makes it not blind.
    - context that reached the session with no tool call of its own (its prompt, hook output,
      memory and CLAUDE.md attachments, every non-assistant row except tool results) is hashed
      into ``startup_context_sha256`` and scanned for detector markers (``detector_markers``); a
      hit makes it not blind. Tool results are not scanned: they hold Orion's replies.
    ``finished_at`` is the transcript time of its last Write (the labels)."""
    counts = {"show": 0, "read_own_output": 0, "write_labels": 0}
    other: List[str] = []
    finished_at: Optional[str] = None
    show_re = re.compile(
        r"^(?:\S*python3?\S*\s+)?\S*check_voice_habit_labels\.py show " + re.escape(sample_hash)
        + r"(?:\s+--(?:part|habits)(?:\s+|=)[\w/,.-]+)*$"
    )
    show_ids: set = set()
    own_outputs: set = set()
    handed_back = False
    markers = detector_markers()
    context = hashlib.sha256()
    context_hits: set = set()
    for row in rows:
        msg = row.get("message") or {}
        content = msg.get("content")
        if row.get("type") != "assistant":
            if row.get("type") == "user" and isinstance(content, list):
                ctx_text = " ".join(str(b.get("text") or "") for b in content
                                    if isinstance(b, Mapping) and b.get("type") == "text")
            elif row.get("type") == "user":
                ctx_text = _block_text(content)
            else:
                ctx_text = json.dumps(row, sort_keys=True, default=str)
            if ctx_text:
                context.update(ctx_text.encode())
                context_hits.update(m for m in markers if m in ctx_text)
        if row.get("type") == "user":
            text = _block_text(content) if not isinstance(content, list) else ""
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, Mapping) and block.get("type") == "tool_result":
                        if block.get("tool_use_id") in show_ids:
                            own_outputs.update(_RESULT_PATH_RE.findall(_block_text(block.get("content"))))
                    elif isinstance(block, Mapping) and block.get("type") == "text":
                        text += " " + str(block.get("text") or "")
            if "Subagent hand-back" in text or "<agent-message" in text:
                other.append("incoming_agent_message")
            continue
        if row.get("type") != "assistant" or not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, Mapping) or block.get("type") != "tool_use":
                continue
            name, inp = block.get("name"), block.get("input") or {}
            if handed_back:
                other.append(f"after_handback:{name}")
                continue
            if name == "Bash":
                segments = [seg for seg in _SHELL_SPLIT_RE.split(str(inp.get("command") or "").strip()) if seg]
                shows = [seg for seg in segments if show_re.match(seg)]
                if shows and all(show_re.match(seg) or _CD_RE.fullmatch(seg) for seg in segments):
                    counts["show"] += 1
                    show_ids.add(block.get("id"))
                else:
                    other.append("Bash")
            elif name == "Read" and str(inp.get("file_path") or "") in own_outputs:
                counts["read_own_output"] += 1
            elif name == "Write" and not _inside_git_tree(Path(str(inp.get("file_path") or "/"))):
                counts["write_labels"] += 1
                finished_at = str(row.get("timestamp") or "") or finished_at
            elif name == "SubagentHandback":
                handed_back = True
            else:
                other.append(str(name))
    return {
        "tool_calls": counts,
        "other_calls": other,
        "blind": not other and not context_hits and counts["show"] > 0 and counts["write_labels"] >= 1,
        "finished_at": finished_at,
        "startup_context_covered": True,
        "startup_context_sha256": context.hexdigest(),
        "startup_context_hits": sorted(context_hits)[:20],
    }


def spot_check_summary(spot: Optional[Mapping[str, Any]], habit: str) -> str:
    v = _verdicts(spot).get(habit)
    if not isinstance(v, Mapping):
        return "pending"
    if v.get("verdict") == "definition_rejected":
        return "definition rejected"
    n, d = int(v.get("n") or 0), len(v.get("disagreed") or [])
    return f"agreed {n - d} of {n}" + (f", {d} corrected" if d else "")


def _one_line(text: Any, limit: int = 120) -> str:
    return " ".join(str(text or "").split())[:limit]


def habit_records(
    *,
    habits: Sequence[str],
    sample: Mapping[str, Any],
    labels_meta: Mapping[str, Any],
    labels: Sequence[Mapping[str, Any]],
    detected: Mapping[str, Mapping[str, bool]],
    host: str,
    spot: Optional[Mapping[str, Any]] = None,
    attestation: Optional[Mapping[str, Any]] = None,
    labels_sha256: Optional[str] = None,
    attestation_sha256: Optional[str] = None,
    first_detector_run_at: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Per habit: the four counts plus what they were measured against. No text. Pure."""
    labels = apply_spot_check(labels, spot)
    skipped = sum(1 for row in labels if detected.get(row["correlation_id"]) is None)
    out: Dict[str, Dict[str, Any]] = {}
    for name in habits:
        pairs = [
            (bool(row[name]), bool(detected[row["correlation_id"]][name]))
            for row in labels
            if detected.get(row["correlation_id"]) is not None
        ]
        out[name] = {
            **confusion(pairs).as_dict(),
            "detector_fingerprint": HABITS_BY_NAME[name].fingerprint,
            "labeled_habits": list(labels_meta.get("habits") or habits),
            "definition_sha256": labels_meta.get("definitions_sha256"),
            "sample": {
                "rule": sample["rule"],
                "seed": sample["seed"],
                "n": len(sample["ids"]),
                "sample_sha256": sample["sample_hash"],
            },
            "labels": {
                "labeler": labels_meta.get("labeler"),
                # When the freeze command ran (not when the labeler stopped).
                "frozen_at": labels_meta.get("finished_at"),
                # When the labeler stopped: its own last write, from its transcript attestation only.
                "labeler_finished_at": (attestation or {}).get("finished_at"),
                # The timeline check enforces, committed so it is checkable from git (round 3, Q3).
                "first_detector_run_at": first_detector_run_at,
                "attested_at": (attestation or {}).get("attested_at"),
                # Best-effort record of the labeler's tool calls, not proof (see attest_transcript).
                "blind_attestation": (
                    {k: attestation[k] for k in ("blind", "tool_calls", "other_calls", "transcript_sha256",
                                                 "startup_context_covered", "startup_context_sha256",
                                                 "startup_context_hits") if k in attestation}
                    | {"attestation_sha256": attestation_sha256}
                    if attestation else None
                ),
                # sha256 of the private labels file, so any copy of it can be checked against this record.
                "labels_sha256": labels_sha256,
                "juniper_spot_check": spot_check_summary(spot, name),
                "spot_check_status": spot_check_status(spot, name),
                # The spot-check list her verdict was given on (check verified it is unchanged).
                "spot_list_sha256": (spot or {}).get("list_sha256") if name in _verdicts(spot) else None,
                # Where Juniper gave the verdict (her chat message), so a recorded verdict can be
                # checked against her own words (round 3, Q2).
                "spot_check_by": (_verdicts(spot).get(name) or {}).get("by"),
                "spot_check_source": (_verdicts(spot).get(name) or {}).get("source"),
                # Correlation ids Juniper flipped (no reply text). Empty/absent when agreed or pending.
                "spot_check_disagreed_correlation_ids": (
                    [
                        str(d["correlation_id"])
                        for d in ((_verdicts(spot).get(name) or {}).get("disagreed") or [])
                        if isinstance(d, Mapping) and d.get("correlation_id")
                    ]
                    or None
                ),
                # Why a definition was rejected: one line and its hash, so a dark habit says why.
                "spot_check_reason": _one_line((_verdicts(spot).get(name) or {}).get("reason")) or None,
                "spot_check_reason_sha256": (
                    hashlib.sha256(str((_verdicts(spot).get(name) or {}).get("reason")).encode()).hexdigest()
                    if (_verdicts(spot).get(name) or {}).get("reason") else None
                ),
            },
            "checked_on_host": host,
            "unmeasurable_or_missing": skipped,
        }
    return out


def _spot_labels(record: Mapping[str, Any] | None) -> Mapping[str, Any]:
    labels = (record or {}).get("labels") if isinstance(record, Mapping) else None
    return labels if isinstance(labels, Mapping) else {}


def _spot_list_sha_ok(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _spot_committed_protects(labels: Mapping[str, Any]) -> bool:
    """Committed agreed/corrected + list sha must not be wiped by a pending recompute."""
    return labels.get("spot_check_status") in SPOT_CLEARS and _spot_list_sha_ok(labels.get("spot_list_sha256"))


def _spot_incoming_supersedes(labels: Mapping[str, Any]) -> bool:
    """Incoming may replace a protected record only with a real spot verdict on a list sha."""
    status = labels.get("spot_check_status")
    return status in (*SPOT_CLEARS, "definition_rejected") and _spot_list_sha_ok(labels.get("spot_list_sha256"))


def merge_quality(existing: Mapping[str, Any], records: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Replace only the given habits' records; keep every other habit's.

    Refuses to replace a habit whose committed ``spot_check_status`` is ``agreed`` or
    ``corrected`` (with a valid ``spot_list_sha256``) unless the incoming record also carries
    a spot verdict (``agreed`` / ``corrected`` / ``definition_rejected``) with a valid list sha.
    Same-list re-check or a new-list supersede both pass; a blind recompute that would restore
    ``pending`` and the unflipped counts does not.
    """
    habits = dict((existing or {}).get("habits") or {})
    for name, new_rec in records.items():
        old_labels = _spot_labels(habits.get(name) if isinstance(habits.get(name), Mapping) else None)
        if _spot_committed_protects(old_labels) and not _spot_incoming_supersedes(_spot_labels(new_rec)):
            old_sha = str(old_labels.get("spot_list_sha256") or "")
            new_labels = _spot_labels(new_rec)
            raise SystemExit(
                f"refused: habit {name} has committed spot_check_status="
                f"{old_labels.get('spot_check_status')} on spot_list_sha256={old_sha[:12]}…; "
                f"re-run spot-check (same or new list) before --write-quality "
                f"(incoming status={new_labels.get('spot_check_status')!r}, "
                f"list_sha={(str(new_labels.get('spot_list_sha256') or '')[:12] or None)!r})"
            )
        habits[name] = new_rec
    return {"bar": {"precision": MIN_PRECISION, "recall": MIN_RECALL}, "habits": dict(sorted(habits.items()))}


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
    meta, rows = lines[0], lines[1:]
    if not meta.get("habits"):  # rounds frozen before the field existed: the habits labeled
        meta["habits"] = [n for n in HABIT_NAMES if rows and n in rows[0]]
    return meta, rows


def _attest_path(h: str) -> Path:
    return eval_root() / "labels" / f"{h}.labeler.json"


def load_attestation(h: str) -> Optional[Dict[str, Any]]:
    p = _attest_path(h)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def labels_file_sha(h: str) -> Optional[str]:
    p = _labels_path(h)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def cmd_attest_labeler(args) -> int:
    """Record what the labeler session did, from its own transcript (Orion, #4319 Q4-Q5)."""
    h = args.sample_hash
    path = Path(args.transcript)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rec = attest_transcript(rows, h)
    rec["transcript_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    rec["transcript"] = str(path)
    rec["sample_hash"] = h
    rec["attested_at"] = _now().isoformat()
    _write_private(_attest_path(h), json.dumps(rec, indent=1))
    print(f"labeler: blind={rec['blind']} calls={rec['tool_calls']} other={rec['other_calls']} "
          f"finished_at={rec['finished_at']}")
    return 0 if rec["blind"] else 1


def _spotlist_meta_path(h: str) -> Path:
    return eval_root() / "labels" / f"{h}.spotlist.json"


def expected_spot_list_sha(h: str, meta: Mapping[str, Any]) -> Optional[str]:
    """The list sha written by the newest `spot-list` (or `freeze`). Pure over the files."""
    p = _spotlist_meta_path(h)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8")).get("list_sha256")
    return meta.get("spot_list_sha256")


def _spot_path(h: str) -> Path:
    return eval_root() / "labels" / f"{h}.spot.json"


def load_spot(h: str) -> Optional[Dict[str, Any]]:
    p = _spot_path(h)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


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


def _texts(ids: Sequence[str], since: str = SAMPLE_SINCE, until: str = SAMPLE_UNTIL) -> Dict[str, str]:
    conn = _connect()
    try:
        rows = _fetch(conn, SQL_TEXT, (list(ids), MIN_REPLY_CHARS, since, until))
    finally:
        conn.close()
    # The rule of record (in_population); SQL_TEXT already filters source and length the same way.
    return {
        str(r["correlation_id"]): str(r["response"] or "")
        for r in rows
        if in_population(VOICE_SOURCE, str(r["response"] or ""))
    }


def cmd_sample(args) -> int:
    conn = _connect()
    try:
        rows = _fetch(conn, SQL_CANDIDATES, (MIN_REPLY_CHARS, args.since, args.until))
    finally:
        conn.close()
    ids = select_sample(rows, n=args.n, seed=args.seed)
    h = sample_hash(ids)
    rule = SAMPLE_RULE.format(min_chars=MIN_REPLY_CHARS, since=args.since, until=args.until)
    rec = {"sample_hash": h, "rule": rule, "seed": args.seed, "ids": ids, "since": args.since,
           "until": args.until, "created_at": _now().isoformat()}
    if _sample_path(h).exists():
        print(f"sample {h} already stored (same ids); not rewritten")
    else:
        _write_private(_sample_path(h), json.dumps(rec, indent=1))
    print(f"candidates={len(rows)} picked={len(ids)} seed={args.seed}")
    print(f"rule: {rule}")
    print(f"sample_sha256={h}")
    return 0


def _sample_window(sample: Mapping[str, Any]) -> tuple[str, str]:
    return str(sample.get("since") or SAMPLE_SINCE), str(sample.get("until") or SAMPLE_UNTIL)


def parse_part(raw: str, n_ids: int) -> tuple[int, int]:
    try:
        part, parts = (int(x) for x in raw.split("/"))
    except ValueError:
        raise SystemExit(f"--part must look like k/N, got {raw!r}")
    if not 1 <= part <= parts or parts > max(1, n_ids):
        raise SystemExit(f"--part {raw}: need 1 <= k <= N <= {n_ids}")
    return part, parts


def cmd_show(args) -> int:
    """For the blind labeler: definitions, then the replies of one part. No detector output."""
    sample = load_sample(args.sample_hash)
    habits = parse_habits(args.habits)
    ids = list(sample["ids"])
    part, parts = parse_part(args.part, len(ids))
    size = -(-len(ids) // parts)
    chunk = ids[(part - 1) * size: part * size]
    texts = _texts(chunk, *_sample_window(sample))
    print("HABIT DEFINITIONS (label each reply for each habit, true or false, with a certainty 0-1):")
    for name in habits:
        print(f"- {name}: {HABITS_BY_NAME[name].definition}")
    print("")
    for i, cid in enumerate(chunk, start=(part - 1) * size + 1):
        print(f"===== reply {i} of {len(ids)}  correlation_id={cid} =====")
        print(texts.get(cid, "(missing)"))
        print("")
    return 0


def _spot_check_markdown(h: str, items: Sequence[Mapping[str, Any]], texts: Mapping[str, str]) -> str:
    out = [
        "# Voice mirror: your spot check of the blind labels",
        "",
        "A separate agent session labeled 60 of Orion's Hub replies, blind, from the plain-word",
        f"definition only. Items 1-{SPOT_LEAST_CERTAIN_N} are its least certain labels; items "
        f"{SPOT_LEAST_CERTAIN_N + 1}-{SPOT_CHECK_N} are drawn at random. For each one, read the reply and",
        "say whether you agree. Tell any agent \"voice mirror spot check: I disagree with 3 and 7\"",
        "(or \"all fine\"). Private file: it holds Orion's reply text and never goes in the repo.",
        "",
        f"Sample: `{h}`",
        "",
    ]
    for i, it in enumerate(items, start=1):
        verdict = "shows it" if it["label"] else "does not show it"
        out += [
            f"## {i}. The labeler says this reply {verdict} (certainty {it['certainty']:.2f}; "
            f"{'one of its least certain' if it.get('picked_by') == 'least_certain' else 'drawn at random'})",
            "",
            f"Habit: {it['habit']}. {HABITS_BY_NAME[it['habit']].definition}",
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
    habits = parse_habits(args.habits)
    labels_path = Path(args.labels)
    if _inside_git_tree(labels_path):
        raise SystemExit(f"refused: {labels_path} is inside a git tree; keep the labeler's file private")
    if first_detector_run(h):
        raise SystemExit(f"refused: a detector run on sample {h[:12]} is already recorded")
    if _labels_path(h).exists():
        raise SystemExit(f"refused: labels for {h[:12]} are already frozen")
    labeler_done = datetime.fromisoformat(args.labeler_finished_at.replace("Z", "+00:00"))
    if labeler_done.tzinfo is None or labeler_done > _now():
        raise SystemExit("refused: --labeler-finished-at must be a past time with a timezone")
    raw = json.loads(labels_path.read_text(encoding="utf-8"))
    labels = validate_labels(raw, sample["ids"], habits)
    meta = {
        "sample_hash": h,
        "habits": habits,
        "labeler": args.labeler,
        "finished_at": _now().isoformat(),  # the freeze time
        "labeler_finished_at": labeler_done.isoformat(),
        "definitions_sha256": definition_sha(habits),
    }
    body = "\n".join(json.dumps(r, sort_keys=True) for r in [meta, *labels]) + "\n"
    _write_private(_labels_path(h), body)
    spot = _write_spot_list(h, sample, labels, habits)
    meta["spot_list_sha256"] = _file_sha(spot)
    body = "\n".join(json.dumps(r, sort_keys=True) for r in [meta, *labels]) + "\n"
    _write_private(_labels_path(h), body)
    positives = {name: sum(1 for r in labels if r[name]) for name in habits}
    print(f"frozen {len(labels)} labels for {h[:12]} at {meta['finished_at']}; positives={positives}")
    print(f"spot-check list for Juniper: {spot}")
    return 0


def _write_spot_list(h: str, sample: Mapping[str, Any], labels: Sequence[Mapping[str, Any]],
                     habits: Sequence[str]) -> Path:
    items = spot_items(labels, h, habits=habits)
    texts = _texts([it["correlation_id"] for it in items], *_sample_window(sample))
    spot = _spot_list_path(h)
    _write_private(spot, _spot_check_markdown(h, items, texts))
    _write_private(_spotlist_meta_path(h), json.dumps(
        {"list_sha256": _file_sha(spot), "rule": SPOT_RULE, "created_at": _now().isoformat()}, indent=1))
    return spot


def cmd_spot_list(args) -> int:
    """(Re)write the spot-check list under SPOT_RULE. Refused once any verdict is recorded."""
    h = args.sample_hash
    if load_spot(h):
        raise SystemExit("refused: a spot-check verdict is already recorded on the current list")
    sample = load_sample(h)
    meta, labels = load_labels(h)
    spot = _write_spot_list(h, sample, labels, meta["habits"])
    print(f"spot-check list for Juniper: {spot} (sha256 {_file_sha(spot)})")
    return 0


def _spot_list_path(h: str) -> Path:
    return eval_root() / f"spot_check_{h[:16]}.md"


def _file_sha(path: Path) -> Optional[str]:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def cmd_spot_check(args) -> int:
    """Juniper's verdict on ONE habit of the spot-check list (items numbered as in the markdown
    file). Each habit needs its own verdict; the list's sha256 is recorded with it (Orion, #4319
    round 2, Q5). Run once per habit."""
    h = args.sample_hash
    meta, labels = load_labels(h)
    habit = args.habit
    if habit not in meta["habits"]:
        raise SystemExit(f"--habit: {habit} was not labeled in this round ({meta['habits']})")
    if sum([bool(args.agree_all), bool(args.disagree), bool(args.reject_definition)]) != 1:
        raise SystemExit("give exactly one of --agree-all, --disagree 3,7, or --reject-definition")
    if args.reject_definition and not (args.reason or "").strip():
        raise SystemExit("--reject-definition needs --reason (one line, no reply text)")
    list_sha = _file_sha(_spot_list_path(h))
    if list_sha is None:
        raise SystemExit(f"no spot-check list at {_spot_list_path(h)}")
    want = expected_spot_list_sha(h, meta)
    if want and want != list_sha:
        raise SystemExit("refused: the spot-check list changed since it was written")
    if not (args.by or "").strip() or not (args.source or "").strip():
        raise SystemExit("--by and --source are required: who gave the verdict and where she said it "
                         "(e.g. 'hub chat 2026-12-03T05:10Z' or 'claude session <id>')")
    items = spot_items(labels, h, habits=meta["habits"])
    mine = [i for i, it in enumerate(items, start=1) if it["habit"] == habit]
    picked = [int(x) for x in (args.disagree or "").split(",") if x.strip()]
    if any(i not in mine for i in picked):
        raise SystemExit(f"--disagree numbers for {habit} must be among {mine}")
    if args.reject_definition:
        verdict = "definition_rejected"
    else:
        verdict = "corrected" if picked else "agreed"
    spot = load_spot(h) or {"sample_hash": h, "verdicts": {}}
    if spot.get("list_sha256") and spot["list_sha256"] != list_sha:
        raise SystemExit("refused: an earlier verdict was given on a different spot-check list")
    spot["list_sha256"] = list_sha
    spot.setdefault("verdicts", {})[habit] = {
        "verdict": verdict,
        "n": len(mine),
        "disagreed": [{"correlation_id": items[i - 1]["correlation_id"]} for i in picked],
        "reason": _one_line(args.reason, 200) if args.reject_definition else "",
        "recorded_at": _now().isoformat(),
        "by": _one_line(args.by, 60),
        "source": _one_line(args.source, 200),
        "stdin_was_tty": bool(sys.stdin.isatty()),
    }
    _write_private(_spot_path(h), json.dumps(spot, indent=1))
    print(f"spot check recorded for {habit}: {spot_check_summary(spot, habit)}; re-run `check` to apply it")
    return 0


def score(h: str, habits: Sequence[str], *, host: str, record_run: bool = True) -> Dict[str, Dict[str, Any]]:
    """Run the detector on the sample and return per-habit records. With ``record_run`` the first
    detector run is recorded, and labels finished after it are refused."""
    sample = load_sample(h)
    meta, labels = load_labels(h)
    missing = [n for n in habits if n not in meta["habits"]]
    if missing:
        raise SystemExit(f"refused: sample {h[:12]} was not labeled for {missing}")
    if meta.get("definitions_sha256") != definition_sha(meta["habits"]):
        raise SystemExit("refused: the habit definitions changed since these labels were made")
    # attest-labeler runs before check; no attestation, no check, and no fallback to a
    # self-reported finish time (Orion, #4319 round 2, Q1 and Q4).
    attestation = load_attestation(h)
    if not attestation or attestation.get("sample_hash") != h or not attestation.get("finished_at"):
        raise SystemExit(f"refused: run `attest-labeler {h[:12]} --transcript <labeler JSONL>` first")
    spot = load_spot(h)
    if spot and spot.get("list_sha256") != _file_sha(_spot_list_path(h)):
        raise SystemExit("refused: the spot-check list changed after Juniper's verdict")
    first = first_detector_run(h)
    if record_run:
        first = record_detector_run(h, _now().isoformat())
        if not labels_frozen_before(meta["finished_at"], first):
            raise SystemExit(f"refused: labels finished {meta['finished_at']} after the first detector run {first}")
        done = str(attestation["finished_at"])
        if not labels_frozen_before(done.replace("Z", "+00:00"), first):
            raise SystemExit(f"refused: the labeler finished {done}, after the first detector run {first}")
    texts = _texts(sample["ids"], *_sample_window(sample))
    detected: Dict[str, Dict[str, bool]] = {}
    for cid in sample["ids"]:
        found = measure_voice_habits(texts.get(cid, ""))
        if found is not None:
            detected[cid] = {name: found[name] for name in habits}
    return habit_records(
        habits=habits, sample=sample, labels_meta=meta, labels=labels, detected=detected,
        host=host, spot=spot, attestation=attestation, labels_sha256=labels_file_sha(h),
        attestation_sha256=_file_sha(_attest_path(h)), first_detector_run_at=first,
    )


def cmd_check(args) -> int:
    h = args.sample_hash
    habits = parse_habits(args.habits)
    _, _ = load_labels(h)  # refuse before recording a detector run when nothing is frozen
    records = score(h, habits, host=args.host)
    for name, c in records.items():
        print(
            f"{name}: sample={h[:12]} n={c['sample']['n']} unmeasurable_or_missing={c['unmeasurable_or_missing']} "
            f"tp={c['tp']} fp={c['fp']} fn={c['fn']} tn={c['tn']} "
            f"precision={c['precision']} recall={c['recall']} spot_check={c['labels']['juniper_spot_check']} "
            f"{'PASS' if c['passes'] else 'FAIL'} (bar p>={MIN_PRECISION} r>={MIN_RECALL}); "
            f"clears for Orion: {'yes' if habit_clears(name, c) else 'no'}"
        )
    if args.write_quality:
        out = Path(args.write_quality)
        existing = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        out.write_text(json.dumps(merge_quality(existing, records), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {out} (habits updated: {', '.join(records)})")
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
    sh.add_argument("--habits", help="comma-separated; default every built habit")
    sh.set_defaults(fn=cmd_show)
    f = sub.add_parser("freeze")
    f.add_argument("sample_hash")
    f.add_argument("--labels", required=True)
    f.add_argument("--labeler", default="blind agent session (definitions only)")
    f.add_argument("--labeler-finished-at", required=True,
                   help="ISO time the labeler wrote its labels, as the operator read it; informational only. "
                   "`check` uses the time from `attest-labeler` (the transcript), never this one")
    f.add_argument("--habits", help="comma-separated; default every built habit")
    f.set_defaults(fn=cmd_freeze)
    sp = sub.add_parser("spot-check")
    sp.add_argument("sample_hash")
    sp.add_argument("--habit", required=True, help="the habit this verdict is for (one verdict per habit)")
    sp.add_argument("--agree-all", action="store_true")
    sp.add_argument("--disagree", help="comma-separated item numbers from the spot-check file")
    sp.add_argument("--reject-definition", action="store_true", help="the definition misdescribes the habit: "
                    "a new definition and a new labeling round are needed before it can clear")
    sp.add_argument("--reason", help="one line, why the definition is wrong (no reply text)")
    sp.add_argument("--by", required=True, help="who gave the verdict (no default; round 3, Q2)")
    sp.add_argument("--source", required=True,
                    help="where she gave it, so the record can be checked against her own words")
    sp.set_defaults(fn=cmd_spot_check)
    sl = sub.add_parser("spot-list")
    sl.add_argument("sample_hash")
    sl.set_defaults(fn=cmd_spot_list)
    at = sub.add_parser("attest-labeler")
    at.add_argument("sample_hash")
    at.add_argument("--transcript", required=True, help="the labeler session's Claude Code JSONL transcript")
    at.set_defaults(fn=cmd_attest_labeler)

    c = sub.add_parser("check")
    c.add_argument("sample_hash")
    c.add_argument("--write-quality")
    c.add_argument("--habits", help="comma-separated; default every built habit")
    c.add_argument("--host", default=os.uname().nodename)
    c.set_defaults(fn=cmd_check)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
