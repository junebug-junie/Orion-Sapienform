#!/usr/bin/env python3
"""Propose ORION_BODY_WITNESS_MIN_STRENGTH from Juniper's labeled drives (issue #4744). Read-only.

Body car Phase 6 spec 6.4 "Calibration", acceptance checks 6d and 13
(docs/superpowers/specs/2026-12-09-body-car-phase6-command-mode-spec.md).

What the number does. The car's camera witness (services/orion-vision-retina/app/motion_witness.py) compares a
before frame and an after frame and reports a peak: how far the view shifted (peak_shift_px) and how sharp the
match is (peak_strength). It gives a verdict only when the strength is at or above
ORION_BODY_WITNESS_MIN_STRENGTH: "moved" when the shift is 2 px or more, "not moved" below that. Under the
threshold it gives no verdict (weak_pair). So the threshold answers one question: from what strength up can the
peak's position be trusted?

What this script does, in order:
1. Reads the embodied_action rows that carry a human_label, with the scores stored at witness time
   (witness jsonb: peak_shift_px, peak_strength, threshold). One SELECT. It writes nothing and re-scores nothing:
   a row stored before calibration keeps threshold NULL and witness_reason "uncalibrated".
2. Sorts each labeled pair into a set:
   - fit: "moved" and "not_moved" pairs (wheels on the floor) from earlier sessions;
   - held-out: the most recent labeled session, whole, by orion_session_id, never by row (pairs of one session
     share light and scene). It needs at least 10 moved / not_moved pairs; when the newest session has fewer,
     the next newest session is held out too, until there are 10;
   - check-only: every "wheels_up" and "confounder:<x>" pair. Never in the fit: a wheels-up pair is two
     near-identical frames, so its very strong peak at (0, 0) would pull the threshold up;
   - excluded: arm-proof wiggles (demo_kind = arm_proof), rows with no scores, rows with no session.
3. Fits with one plain rule (FIT_RULE below). The fit needs at least 30 pairs with at least 10 of each label.
   With less, or when the rule cannot separate the pairs, it says what is missing and proposes nothing.
4. Grades the proposal only on pairs the fit never saw: the held-out moved / not_moved pairs, every wheels_up
   pair and every confounder pair. Pass (acceptance check 13): no "moved" verdict on a held-out not_moved pair or
   on a wheels_up pair, and every confounder pair reads "not moved" or weak_pair.

It never selects or prints the "why" column (spec 6.2 "Where why goes": the table is posted on a GitHub issue).

    python3 scripts/body_witness_calibrate.py                 # through scripts/orion_sql_read.py (role orion_readonly)
    python3 scripts/body_witness_calibrate.py --dsn postgresql://orion_readonly@localhost:55432/conjourney
    ORION_BODY_CALIBRATE_DSN=... python3 scripts/body_witness_calibrate.py

Exit code: 0 = a threshold is proposed and it passed the grade; 1 = nothing proposed, or the proposal failed
the grade; 2 = the rows could not be read. Juniper sets the key; this script never does.
"""

from __future__ import annotations

import re
import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
SQL_READ = ROOT / "scripts" / "orion_sql_read.py"
DSN_ENV = "ORION_BODY_CALIBRATE_DSN"

# Same number as services/orion-vision-retina/app/motion_witness.py MIN_SHIFT_PX. A test keeps them equal.
MIN_SHIFT_PX = 2.0
MIN_FIT_PAIRS = 30
MIN_FIT_PER_LABEL = 10
MIN_HELDOUT_PAIRS = 10
FIT_LABELS = ("moved", "not_moved")
CONFOUNDER_PREFIX = "confounder:"

FIT_RULE = (
    "Rule: a fit pair is 'right' when its peak position agrees with its label (moved: shift >= 2 px; "
    "not_moved: shift < 2 px) and 'wrong' when it does not. The proposal is the midpoint between the strongest "
    "wrong pair and the weakest right pair (0 stands in when no pair is wrong). It is refused when a wrong pair "
    "is as strong as a right pair, or when a label has no right pair: then no single strength separates them."
)

# One statement, SELECT only, no semicolon: it passes scripts/orion_sql_read.py check(). No "why" column.
ROWS_SQL = """
SELECT coalesce(json_agg(t ORDER BY t.at, t.action_id), '[]'::json) FROM (
  SELECT action_id, source, demo_kind, human_label, orion_session_id, status, witness_reason,
    coalesce(started_at, stored_at) AS at,
    witness->'peak_shift_px' AS peak_shift_px, witness->'peak_strength' AS peak_strength,
    witness->'threshold' AS threshold
  FROM embodied_action WHERE human_label IS NOT NULL) t
"""


# ----------------------------------------------------------------- pure parts
@dataclass(frozen=True)
class Pair:
    """One labeled row. shift / strength are None when the row stored no scores (late_pair, device_down, ...)."""

    action_id: str
    session: Optional[str]
    label: str                       # moved / not_moved / wheels_up / confounder:<x>
    demo_kind: Optional[str]
    source: Optional[str]
    at: str                          # ISO time text; sorts sessions by recency
    shift: Optional[float]
    strength: Optional[float]
    stored_threshold: Optional[float]
    stored_reason: Optional[str]
    use: str = ""                    # fit / held-out / check-only / excluded: <why>


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def kind_of(label: str) -> str:
    """moved / not_moved / wheels_up / confounder / other."""
    if label in FIT_LABELS or label == "wheels_up":
        return label
    if label.startswith(CONFOUNDER_PREFIX):
        return "confounder"
    return "other"


def to_pairs(rows: list[dict]) -> list[Pair]:
    """Labeled rows only. A row with no human_label is dropped here, so an unlabeled demonstration can never
    reach the fit even if a caller passes it in (acceptance check 6e). Any other key of the row, "why"
    included, is not carried over."""
    out = []
    for r in rows:
        label = (r.get("human_label") or "").strip()
        if not label:
            continue
        out.append(Pair(
            action_id=str(r.get("action_id")), session=(r.get("orion_session_id") or None), label=label,
            demo_kind=r.get("demo_kind"), source=r.get("source"), at=str(r.get("at") or ""),
            shift=_num(r.get("peak_shift_px")), strength=_num(r.get("peak_strength")),
            stored_threshold=_num(r.get("threshold")), stored_reason=r.get("witness_reason")))
    return out


def _exclusion(p: Pair) -> Optional[str]:
    if p.demo_kind == "arm_proof":
        return "arm_proof"
    if p.shift is None or p.strength is None:
        return "no scores"
    if not p.session:
        return "no session"
    if kind_of(p.label) == "other":
        return "unknown label"
    return None


@dataclass
class Split:
    pairs: list[Pair]                           # every labeled row, with .use filled in
    sessions: list[str]                         # oldest first
    heldout_sessions: list[str] = field(default_factory=list)

    def of(self, use: str) -> list[Pair]:
        return [p for p in self.pairs if p.use == use]


def split(pairs: list[Pair], *, min_heldout: int = MIN_HELDOUT_PAIRS) -> Split:
    """Give every pair its set. The held-out set is whole sessions, newest first, until it holds min_heldout
    moved / not_moved pairs. The fit gets moved / not_moved pairs of the sessions before those."""
    usable = [p for p in pairs if _exclusion(p) is None]
    last_seen: dict[str, str] = {}
    for p in usable:
        last_seen[p.session] = max(last_seen.get(p.session, ""), p.at)
    sessions = sorted(last_seen, key=lambda s: (last_seen[s], s))
    heldout: list[str] = []
    held = 0
    for s in reversed(sessions):
        if held >= min_heldout:
            break
        heldout.append(s)
        held += sum(1 for p in usable if p.session == s and p.label in FIT_LABELS)
    out = []
    for p in pairs:
        why = _exclusion(p)
        if why is not None:
            use = f"excluded: {why}"
        elif p.label not in FIT_LABELS:
            use = "check-only"
        elif p.session in heldout:
            use = "held-out"
        else:
            use = "fit"
        out.append(replace(p, use=use))
    return Split(pairs=out, sessions=sessions, heldout_sessions=heldout)


def verdict(shift: float, strength: float, threshold: float) -> str:
    """What the witness says for these stored scores at this threshold: moved / not_moved / weak_pair.
    Same logic as motion_witness.witness_pair (a test keeps the two equal). One limit: the witness compares
    the strength before rounding it, and the row stores it rounded to 6 places. So for a pair within
    0.000001 of the threshold this answer can differ from the witness's own."""
    if strength < threshold:
        return "weak_pair"
    return "moved" if shift >= MIN_SHIFT_PX else "not_moved"


def position_agrees(p: Pair) -> bool:
    return (p.shift >= MIN_SHIFT_PX) == (p.label == "moved")


@dataclass
class Fit:
    threshold: Optional[float]
    missing: list[str]                 # why nothing is proposed; empty when threshold is set
    strongest_wrong: Optional[Pair] = None
    weakest_right: Optional[Pair] = None


def fit_threshold(fit_pairs: list[Pair], heldout_pairs: list[Pair], *, min_pairs: int = MIN_FIT_PAIRS,
                  min_per_label: int = MIN_FIT_PER_LABEL, min_heldout: int = MIN_HELDOUT_PAIRS) -> Fit:
    """FIT_RULE. Only fit_pairs set the number; heldout_pairs are only counted."""
    bad = [p for p in fit_pairs if p.label not in FIT_LABELS or p.demo_kind == "arm_proof"]
    if bad:
        raise ValueError(f"not a fit pair: {bad[0].action_id} ({bad[0].label}, {bad[0].demo_kind})")
    missing = []
    if len(heldout_pairs) < min_heldout:
        missing.append(f"held-out sessions: {len(heldout_pairs)} of {min_heldout} moved / not_moved pairs")
    if len(fit_pairs) < min_pairs:
        missing.append(f"fit set: {len(fit_pairs)} of {min_pairs} pairs from earlier sessions")
    for label in FIT_LABELS:
        n = sum(1 for p in fit_pairs if p.label == label)
        if n < min_per_label:
            missing.append(f"fit set: {n} of {min_per_label} '{label}' pairs from earlier sessions")
    if missing:
        return Fit(None, missing)
    right = [p for p in fit_pairs if position_agrees(p)]
    wrong = [p for p in fit_pairs if not position_agrees(p)]
    for label in FIT_LABELS:
        if not any(p.label == label for p in right):
            where = "off (0, 0)" if label == "moved" else "at (0, 0)"
            missing.append(f"no '{label}' fit pair has its peak {where}: a strength threshold cannot make "
                           f"the witness read '{label}'")
    if missing:
        return Fit(None, missing)
    weakest_right = min(right, key=lambda p: p.strength)
    strongest_wrong = max(wrong, key=lambda p: p.strength) if wrong else None
    floor = strongest_wrong.strength if strongest_wrong else 0.0
    if floor >= weakest_right.strength:
        return Fit(None, [
            f"the pairs overlap: {strongest_wrong.action_id} ({strongest_wrong.label}, shift "
            f"{strongest_wrong.shift:g} px) has the wrong peak position at strength {strongest_wrong.strength:g}, "
            f"and {weakest_right.action_id} ({weakest_right.label}) has the right one at only "
            f"{weakest_right.strength:g}. No single strength separates them"],
            strongest_wrong, weakest_right)
    return Fit(round((floor + weakest_right.strength) / 2.0, 6), [], strongest_wrong, weakest_right)


@dataclass
class Grade:
    passed: bool
    failures: list[str]
    lines: list[str]                   # the readout, one line per group
    notes: list[str]                   # outside the pass rule, but Juniper should see them


def grade(threshold: float, split_: Split) -> Grade:
    """Acceptance check 13, on pairs the fit never saw. Reads the stored scores; changes no row."""
    held = split_.of("held-out")
    check = split_.of("check-only")
    groups = [
        ("held-out moved", [p for p in held if p.label == "moved"], False),
        ("held-out not_moved", [p for p in held if p.label == "not_moved"], True),
        ("wheels_up (every session)", [p for p in check if p.label == "wheels_up"], True),
        ("confounder (every session)", [p for p in check if kind_of(p.label) == "confounder"], True),
    ]
    failures, lines, notes = [], [], []
    for name, ps, moved_is_false in groups:
        reads = [verdict(p.shift, p.strength, threshold) for p in ps]
        lines.append(f"{name}: {len(ps)} pairs; read moved {reads.count('moved')}, "
                     f"not moved {reads.count('not_moved')}, weak_pair {reads.count('weak_pair')}")
        if moved_is_false:
            for p, v in zip(ps, reads):
                if v == "moved":
                    failures.append(f"false 'moved': {p.action_id} ({p.label}) shift {p.shift:g} px "
                                    f"strength {p.strength:g}")
        elif ps:
            if "moved" not in reads:
                notes.append("no held-out 'moved' pair reads moved at this threshold: it would not have "
                             "witnessed one of those drives")
            for p, v in zip(ps, reads):
                if v == "not_moved":
                    notes.append(f"a held-out 'moved' pair reads not moved: {p.action_id} shift {p.shift:g} px "
                                 f"strength {p.strength:g} (outside the pass rule of check 13)")
    for name, ps, _ in groups[2:]:
        if not ps:
            notes.append(f"no {name.split(' ')[0]} pair exists: that part of the grade checked nothing")
    return Grade(not failures, failures, lines, notes)


# A lease id is session:<who>:<uuid> and <who> is the operator's login name. This table is pasted into issues
# and reports, so the name is cut and the uuid shortened (Orion's review of PR #4941, question 11). The session
# column (S1, S2, ...) still tells the sessions apart.
_LEASE_IN_TEXT = re.compile(r"session:[^:\s]+:([0-9a-fA-F]{1,8})[0-9a-fA-F]*")


def redact(text: str) -> str:
    return _LEASE_IN_TEXT.sub(lambda m: f"session:{m.group(1)}", text)


def _fmt(v: Optional[float]) -> str:
    return "-" if v is None else f"{v:g}"


def render(split_: Split, fit: Fit, graded: Optional[Grade]) -> str:
    tag = {s: f"S{i + 1}" for i, s in enumerate(split_.sessions)}
    out = ["Body car witness calibration (issue #4744). Read-only: stored scores, no row re-scored.", "",
           FIT_RULE, ""]
    head = ("session", "action_id", "source", "demo", "label", "set", "shift_px", "strength",
            "stored_threshold", "stored_reason")
    if fit.threshold is not None:
        head += ("reads_at_proposal",)
    table = [head]
    for p in sorted(split_.pairs, key=lambda p: (p.at, p.action_id)):
        row = (tag.get(p.session, "-"), p.action_id, p.source or "-", p.demo_kind or "-", p.label, p.use,
               _fmt(p.shift), _fmt(p.strength), _fmt(p.stored_threshold), p.stored_reason or "-")
        if fit.threshold is not None:
            scored = p.shift is not None and p.strength is not None
            row += (verdict(p.shift, p.strength, fit.threshold) if scored else "-",)
        table.append(row)
    widths = [max(len(str(r[i])) for r in table) for i in range(len(head))]
    out += ["  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip() for r in table]
    fit_pairs = split_.of("fit")
    out += ["",
            f"Sessions, oldest first: {', '.join(tag[s] for s in split_.sessions) or 'none'}. "
            f"Held out: {', '.join(tag[s] for s in split_.heldout_sessions) or 'none'}.",
            f"Fit set: {len(fit_pairs)} pairs "
            f"({sum(1 for p in fit_pairs if p.label == 'moved')} moved, "
            f"{sum(1 for p in fit_pairs if p.label == 'not_moved')} not_moved). "
            f"Held-out: {len(split_.of('held-out'))} pairs. Check-only: {len(split_.of('check-only'))}. "
            f"Excluded: {sum(1 for p in split_.pairs if p.use.startswith('excluded'))}.", ""]
    if fit.threshold is None:
        out.append("No threshold proposed. Missing:")
        out += [f"- {m}" for m in fit.missing]
        return redact("\n".join(out) + "\n")
    wrong = fit.strongest_wrong
    out.append("Strongest wrong fit pair: " + (f"{wrong.strength:g} ({wrong.action_id})" if wrong else
                                               "none, so 0 stands in"))
    out.append(f"Weakest right fit pair: {fit.weakest_right.strength:g} ({fit.weakest_right.action_id})")
    out += ["", f"Proposed: ORION_BODY_WITNESS_MIN_STRENGTH={fit.threshold:g}", "",
            "Grade on pairs the fit never saw (acceptance check 13):"]
    out += [f"- {line}" for line in graded.lines]
    out += [f"- FAIL {f}" for f in graded.failures]
    out += [f"- note: {n}" for n in graded.notes]
    out.append("")
    out.append("PASS: no false 'moved' on held-out not_moved, wheels_up or confounder pairs. Juniper sets the key."
               if graded.passed else "FAIL: do not set this threshold.")
    return redact("\n".join(out) + "\n")


def report(rows: list[dict]) -> tuple[str, int]:
    """(text, exit code) for the rows of ROWS_SQL. No database."""
    split_ = split(to_pairs(rows))
    fit = fit_threshold(split_.of("fit"), split_.of("held-out"))
    graded = grade(fit.threshold, split_) if fit.threshold is not None else None
    return render(split_, fit, graded), (0 if graded is not None and graded.passed else 1)


# ------------------------------------------------------------------- the read
def read_rows(dsn: Optional[str]) -> list[dict]:
    """The labeled rows. With a DSN: one read-only transaction on that connection. Without: through
    scripts/orion_sql_read.py (role orion_readonly, BEGIN READ ONLY). Either way one SELECT, no write."""
    query = " ".join(ROWS_SQL.split())
    if dsn:
        import psycopg2  # noqa: PLC0415 - only this path needs the driver

        conn = psycopg2.connect(dsn)
        try:
            conn.set_session(readonly=True, autocommit=False)
            with conn.cursor() as cur:
                cur.execute(query)
                value = cur.fetchone()[0]
            conn.rollback()
        finally:
            conn.close()
        return json.loads(value) if isinstance(value, str) else list(value or [])
    proc = subprocess.run([sys.executable, str(SQL_READ), query], capture_output=True, text=True, timeout=120,
                          check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:500] or "orion_sql_read.py failed")
    return json.loads(proc.stdout.strip() or "[]")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--dsn", default=os.environ.get(DSN_ENV) or None,
                    help=f"Postgres DSN of a read-only role (default: the {DSN_ENV} env key, else "
                         "scripts/orion_sql_read.py as orion_readonly)")
    args = ap.parse_args(argv)
    try:
        rows = read_rows(args.dsn)
    except Exception as exc:  # noqa: BLE001 - one plain line, whatever the driver raised
        print(f"cannot read embodied_action: {exc}", file=sys.stderr)
        print("If a column is missing, services/orion-sql-db/manual_migration_embodied_body_v2.sql is not applied. "
              "If permission is denied, apply scripts/sql/2026-12-08_grant_orion_readonly_embodied_body.sql.",
              file=sys.stderr)
        return 2
    text, code = report(rows)
    sys.stdout.write(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
