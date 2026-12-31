#!/usr/bin/env python3
"""Read-only: baseline of Orion's reply tone dials, and which dials separate
Juniper's good_tone turns from bad_tone turns.

## Why this exists

P0 of the dynamic personality graph design (PR #2726, section 5 "Tone"). The
current voice is generic assistant prose; before anything tries to move it,
this measures where it sits today on the structural dials in
``orion/personality/tone_dials.py``. The baseline is the thing to move AWAY
from, not a target.

## What it reads

- ``chat_history_log`` over ``--window-days``. Rows with a non-empty
  ``prompt`` and ``response`` are chat replies. Rows with an empty prompt are
  Orion's own outreach; they are reported as a separate group, never mixed.
- ``chat_response_feedback`` joined on ``target_correlation_id =
  chat_history_log.correlation_id``. ``good_tone`` is one side; ``bad_tone``
  (new) plus ``incorrect_tone`` (historical name) is the other. Thumbs
  ``up`` vs ``down`` is reported too, as a coarser secondary split.

- ``cockpit_turn_sighting`` (finalize stage) for the model that served each
  turn, so the weekly table can also be split by served model.
- Per ISO week (all three groups: chat replies, outreach, both together,
  and again per served model), the ", not X" contrast-frame habit: share of replies with at least one
  hit, hits per 100 words (pooled), and the dash share beside it for
  comparison. Only replies longer than ``--min-chars`` (default 40) count
  here, so one-word acks do not dilute the share. Re-run to see the trend.
- With ``--voice-habits``: the voice mirror's weekly table
  (docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md). Per ISO
  week, ``voice_rates`` from ``orion/personality/voice_habits.py`` over Orion's
  Hub replies only (``source='hub_orion'``), longer than 200 characters, one
  row per ``correlation_id``, split by served model. This is the one
  re-runnable script for the mirror's weekly numbers.

## What it writes

Nothing to any DB (read-only session, enforced by
``orion.db_readonly.open_readonly_connection``). Writes ``baseline.json`` and
``summary.txt`` to ``--out-dir``.

## Disclosed scoping

- Feedback n is tiny. Any split with fewer than ``MIN_SEPARATION_N`` rows on
  either side prints "insufficient n" instead of a number.
- Separation is Cliff's delta (good vs bad): +1 means every good reply scores
  higher than every bad one on that dial, -1 the reverse, 0 no separation.

Usage::

    POSTGRES_URI=postgresql://postgres:postgres@localhost:55432/conjourney \\
        python3 scripts/analysis/measure_tone_dial_baseline.py --window-days 60
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from orion.personality.tone_dials import DIAL_NAMES, measure_tone_dials  # noqa: E402
from orion.personality.voice_habits import (  # noqa: E402
    HABIT_NAMES,
    MIN_REPLY_CHARS,
    VOICE_SOURCE,
    in_population,
    voice_rates,
)

MIN_SEPARATION_N = 5
WEEKLY_MIN_CHARS = 40
WEEKLY_GROUPS = ("chat_replies", "outreach", "all")
UNKNOWN_MODEL = "(no finalize sighting)"
GOOD_CATEGORIES = frozenset({"good_tone"})
BAD_CATEGORIES = frozenset({"bad_tone", "incorrect_tone"})

# served_model: the model the turn's finalize stage reports it actually
# served (cockpit_turn_sighting.raw.fcc_served_model, written by
# orion/harness/fcc_motor.py). NULL when the turn has no finalize sighting.
SQL_HISTORY = """
SELECT h.correlation_id, h.prompt, h.response, h.created_at, h.source, m.served_model
FROM chat_history_log h
LEFT JOIN LATERAL (
  SELECT s.raw->>'fcc_served_model' AS served_model
  FROM cockpit_turn_sighting s
  WHERE s.correlation_id = h.correlation_id
    -- CASE makes Postgres check the stage before it reads raw: raw holds whole motor prompts,
    -- and reading it for every stage row timed the query out at 60 s (2026-12-02; 1.2 s now).
    AND CASE WHEN s.stage = 'finalize' THEN s.raw->>'fcc_served_model' IS NOT NULL ELSE false END
  ORDER BY s.seq DESC
  LIMIT 1
) m ON true
WHERE h.created_at >= (now() AT TIME ZONE 'utc') - make_interval(days => %s)
  AND coalesce(btrim(h.response), '') <> ''
ORDER BY h.created_at DESC
"""

SQL_FEEDBACK = """
SELECT target_correlation_id, feedback_value, categories
FROM chat_response_feedback
WHERE target_correlation_id IS NOT NULL
"""


def _dsn() -> str:
    """The orion_readonly role only (ORION_READONLY_PG_DSN). No superuser fallback: a missing
    DSN is a refusal, not a quiet postgres:postgres session (Orion, PR #4319 Q10)."""
    from orion.db_readonly import READONLY_DSN_ENV, readonly_dsn

    dsn = readonly_dsn()
    if not dsn:
        raise SystemExit(f"refused: set {READONLY_DSN_ENV} to an orion_readonly DSN (no superuser fallback)")
    return dsn


# ---------------------------------------------------------------- pure stats


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Linear-interpolated percentile, q in [0, 1]. None for no values."""
    if not values:
        return None
    s = sorted(values)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 4)


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """P(a > b) - P(a < b) over all pairs. None if either side is empty."""
    if not a or not b:
        return None
    gt = lt = 0
    for x in a:
        for y in b:
            if x > y:
                gt += 1
            elif x < y:
                lt += 1
    return round((gt - lt) / (len(a) * len(b)), 4)


def dial_stats(values: Sequence[float]) -> Dict[str, Any]:
    """Median / p10 / p90 / fraction-zero plus a degeneracy flag."""
    n = len(values)
    if n == 0:
        return {"n": 0, "median": None, "p10": None, "p90": None, "fraction_zero": None, "degenerate": "no_data"}
    frac_zero = round(sum(1 for v in values if v == 0) / n, 4)
    if frac_zero == 1.0:
        degenerate = "always_zero"
    elif len(set(values)) == 1:
        degenerate = "constant"
    elif frac_zero >= 0.95:
        degenerate = "near_always_zero"
    else:
        degenerate = None
    return {
        "n": n,
        "median": percentile(values, 0.5),
        "p10": percentile(values, 0.1),
        "p90": percentile(values, 0.9),
        "fraction_zero": frac_zero,
        "degenerate": degenerate,
    }


def group_stats(dial_rows: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, Any]]:
    return {name: dial_stats([r[name] for r in dial_rows]) for name in DIAL_NAMES}


def separation(good: Sequence[Dict[str, float]], bad: Sequence[Dict[str, float]]) -> Dict[str, Any]:
    """Per-dial good-vs-bad medians and Cliff's delta (or 'insufficient n')."""
    enough = len(good) >= MIN_SEPARATION_N and len(bad) >= MIN_SEPARATION_N
    dials: Dict[str, Any] = {}
    for name in DIAL_NAMES:
        g = [r[name] for r in good]
        b = [r[name] for r in bad]
        dials[name] = {
            "good_median": percentile(g, 0.5),
            "bad_median": percentile(b, 0.5),
            "cliffs_delta": cliffs_delta(g, b) if enough else "insufficient n",
        }
    return {"n_good": len(good), "n_bad": len(bad), "sufficient_n": enough, "dials": dials}


# ------------------------------------------------------------ weekly trend


def _week_start(ts: Any) -> Optional[date]:
    """Monday of the ISO week holding ``ts`` (a datetime/date or ISO string)."""
    if isinstance(ts, str):
        try:
            ts = datetime.fromisoformat(ts)
        except ValueError:
            return None
    if isinstance(ts, datetime):
        ts = ts.date()
    if not isinstance(ts, date):
        return None
    return ts - timedelta(days=ts.weekday())


def contrast_not_by_week(
    history: Iterable[Dict[str, Any]],
    *,
    min_chars: int = WEEKLY_MIN_CHARS,
    window_start: Optional[date] = None,
    today: Optional[date] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Per ISO week and group: replies, share with >=1 ", not X" frame,
    pooled frames per 100 words, and share with >=1 dash. Groups are
    chat_replies / outreach / all, plus one ``model:<served_model>`` group
    per model that served the reply (all replies, chat and outreach).
    ``model:<synthetic>`` is what the CLI reports for a reply it wrote
    itself (an error or stop message), not a real model. A week is marked
    ``partial`` when ``window_start`` falls after its Monday or ``today``
    falls before its Sunday: its n is a stub, so compare its share with care.
    ``min_chars`` counts raw characters (code included) to match the
    hand-run SQL baseline (``length(response) > 40``). Pure."""
    acc: Dict[str, Dict[date, Dict[str, int]]] = {g: {} for g in WEEKLY_GROUPS}
    by_model: Dict[str, Dict[date, Dict[str, int]]] = {}
    for row in history:
        response = row.get("response") or ""
        if len(response) <= min_chars:
            continue
        week = _week_start(row.get("created_at"))
        if week is None:
            continue
        dials = measure_tone_dials(response)
        if dials is None:
            continue
        group = "chat_replies" if (row.get("prompt") or "").strip() else "outreach"
        model = (row.get("served_model") or "").strip() or UNKNOWN_MODEL
        buckets = [acc[group], acc["all"], by_model.setdefault("model:" + model, {})]
        for bucket in buckets:
            w = bucket.setdefault(week, {"n": 0, "with_contrast": 0, "frames": 0, "words": 0, "with_dash": 0})
            w["n"] += 1
            w["with_contrast"] += int(dials.contrast_not_count > 0)
            w["frames"] += dials.contrast_not_count
            w["words"] += dials.word_count
            w["with_dash"] += int(dials.em_dash_per_100_words > 0)
    acc.update(sorted(by_model.items()))
    out: Dict[str, List[Dict[str, Any]]] = {}
    for g in acc:
        out[g] = [
            {
                "week": wk.isoformat(),
                "iso_week": "%d-W%02d" % wk.isocalendar()[:2],
                "n": w["n"],
                "share_with_contrast_not": round(w["with_contrast"] / w["n"], 4),
                "contrast_not_per_100_words": _pooled_per_100(w["frames"], w["words"]),
                "share_with_dash": round(w["with_dash"] / w["n"], 4),
                "partial": bool(
                    (window_start is not None and window_start > wk)
                    or (today is not None and today < wk + timedelta(days=6))
                ),
            }
            for wk, w in sorted(acc[g].items())
        ]
    return out


def _pooled_per_100(count: int, words: int) -> float:
    return round(100.0 * count / words, 4) if words else 0.0


SYNTHETIC_MODEL = "<synthetic>"


def voice_habits_by_week(
    history: Iterable[Dict[str, Any]],
    *,
    min_chars: int = MIN_REPLY_CHARS,
    window_start: Optional[date] = None,
    today: Optional[date] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Per ISO week: ``voice_rates`` over Orion's Hub replies (``source='hub_orion'``) longer than
    ``min_chars`` raw characters, one reply per ``correlation_id`` (the newest: ``SQL_HISTORY`` is
    ordered newest first). One ``model:<served_model>`` group per model that served the reply.
    Group ``all`` pools the real models only: ``<synthetic>`` (the CLI's own made-up message) and
    replies with no finalize model are left out of it and reported in their own groups (spec rev 4).
    Pure."""
    seen: set = set()
    texts: Dict[str, Dict[date, List[str]]] = {"all": {}}
    for row in history:
        response = row.get("response") or ""
        if min_chars == MIN_REPLY_CHARS:
            if not in_population(row.get("source"), response):
                continue
        elif (row.get("source") or "") != VOICE_SOURCE or len(response) <= min_chars:
            continue
        corr = row.get("correlation_id")
        if corr:
            if corr in seen:
                continue
            seen.add(corr)
        week = _week_start(row.get("created_at"))
        if week is None:
            continue
        model = (row.get("served_model") or "").strip() or UNKNOWN_MODEL
        groups = ["model:" + model]
        if model not in (UNKNOWN_MODEL, SYNTHETIC_MODEL):
            groups.append("all")
        for group in groups:
            texts.setdefault(group, {}).setdefault(week, []).append(response)
    out: Dict[str, List[Dict[str, Any]]] = {}
    for group in ["all"] + sorted(g for g in texts if g != "all"):
        rows: List[Dict[str, Any]] = []
        for wk, replies in sorted(texts[group].items()):
            rates = voice_rates(replies)
            rows.append(
                {
                    "week": wk.isoformat(),
                    "iso_week": "%d-W%02d" % wk.isocalendar()[:2],
                    **rates.as_dict(),
                    "partial": bool(
                        (window_start is not None and window_start > wk)
                        or (today is not None and today < wk + timedelta(days=6))
                    ),
                }
            )
        out[group] = rows
    return out


def _pct(share: Optional[float]) -> str:
    return "n/a" if share is None else f"{100 * share:5.1f}%"


def render_voice_habits(weekly: Dict[str, List[Dict[str, Any]]], min_chars: int = MIN_REPLY_CHARS) -> List[str]:
    out: List[str] = []
    for group, rows in weekly.items():
        out.append("")
        out.append(
            f"[voice_habits_by_week:{group}]  source=hub_orion, replies > {min_chars} chars; "
            "share of replies showing each habit | words per reply"
        )
        for r in rows:
            shares = "  ".join(f"{name}={_pct(r['shares'][name])}" for name in HABIT_NAMES)
            out.append(
                f"  {r['iso_week']} ({r['week']})  n={r['n']:4d}  {shares}  words={r['words_per_reply']}"
                + ("  (partial week)" if r.get("partial") else "")
            )
    return out


# ------------------------------------------------------------ row assembly


def _newest_first_key(row: Mapping[str, Any]) -> tuple:
    """Sort key: newest created_at first; rows without a time last; ties by correlation_id."""
    at = row.get("created_at")
    if isinstance(at, datetime):
        at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
        return (0, -at.timestamp(), str(row.get("correlation_id") or ""))
    return (1, 0.0, str(row.get("correlation_id") or ""))


def build_report(
    history: Iterable[Dict[str, Any]],
    feedback: Iterable[Dict[str, Any]],
    *,
    window_days: int,
    weekly_min_chars: int = WEEKLY_MIN_CHARS,
    voice_habits: bool = False,
    feedback_readable: bool = True,
) -> Dict[str, Any]:
    """history rows: correlation_id, prompt, response. feedback rows:
    target_correlation_id, feedback_value, categories. Pure."""
    # Newest first, explicitly (Orion, #4319 round 2, Q8): the fold below keeps the first copy of a
    # repeated correlation_id, so the result must not depend on the order SQL happened to return.
    history = sorted(history, key=_newest_first_key)
    now = datetime.now(timezone.utc)
    chat: List[Dict[str, float]] = []
    outreach: List[Dict[str, float]] = []
    by_corr: Dict[str, Dict[str, float]] = {}
    skipped_unmeasurable = 0
    for row in history:
        dials = measure_tone_dials(row.get("response") or "")
        if dials is None:
            skipped_unmeasurable += 1
            continue
        d = dials.as_dict()
        if (row.get("prompt") or "").strip():
            chat.append(d)
            if row.get("correlation_id"):
                # SQL_HISTORY is newest first: keep the first copy seen, so the newest copy of a
                # repeated correlation_id wins here too, as in voice_habits_by_week (Orion, #4319 Q9).
                by_corr.setdefault(row["correlation_id"], d)
        else:
            outreach.append(d)

    # One verdict per feedback row; a turn rated twice counts twice (disclosed
    # in the output via n). Only chat replies are joined.
    good_tone: List[Dict[str, float]] = []
    bad_tone: List[Dict[str, float]] = []
    thumbs_up: List[Dict[str, float]] = []
    thumbs_down: List[Dict[str, float]] = []
    # Fold feedback per turn first: a turn rated both ways (two rows) is
    # contested and goes into neither side of a split.
    feedback_rows = 0
    per_turn: Dict[str, Dict[str, set]] = {}
    for fb in feedback:
        feedback_rows += 1
        corr = fb.get("target_correlation_id") or ""
        if corr not in by_corr:
            continue
        turn = per_turn.setdefault(corr, {"cats": set(), "values": set()})
        turn["cats"] |= set(fb.get("categories") or [])
        turn["values"].add((fb.get("feedback_value") or "").lower())
    joined = len(per_turn)
    for corr, turn in per_turn.items():
        d = by_corr[corr]
        good, bad = bool(turn["cats"] & GOOD_CATEGORIES), bool(turn["cats"] & BAD_CATEGORIES)
        if good and not bad:
            good_tone.append(d)
        elif bad and not good:
            bad_tone.append(d)
        if turn["values"] == {"up"}:
            thumbs_up.append(d)
        elif turn["values"] == {"down"}:
            thumbs_down.append(d)

    report: Dict[str, Any] = {
        "generated_at": now.isoformat(),
        "window_days": window_days,
        "counts": {
            "chat_replies": len(chat),
            "outreach": len(outreach),
            "skipped_unmeasurable": skipped_unmeasurable,
            "feedback_rows": feedback_rows,
            "feedback_joined_in_window": joined,
            # False when orion_readonly cannot SELECT chat_response_feedback: the separation
            # sections are then empty because the table was unreadable, not because no one rated.
            "feedback_readable": feedback_readable,
        },
        "groups": {"chat_replies": group_stats(chat), "outreach": group_stats(outreach)},
        "separation": {
            "good_tone_vs_bad_tone": separation(good_tone, bad_tone),
            "thumbs_up_vs_down": separation(thumbs_up, thumbs_down),
        },
        "weekly_min_chars": weekly_min_chars,
        "contrast_not_by_week": contrast_not_by_week(
            history,
            min_chars=weekly_min_chars,
            window_start=(now - timedelta(days=window_days)).date(),
            today=now.date(),
        ),
    }
    if voice_habits:
        report["voice_habits_min_chars"] = MIN_REPLY_CHARS
        report["voice_habits_by_week"] = voice_habits_by_week(
            history,
            window_start=(now - timedelta(days=window_days)).date(),
            today=now.date(),
        )
    return report


def render_summary(report: Dict[str, Any]) -> str:
    c = report["counts"]
    out = [
        f"Tone dial baseline, last {report['window_days']} days (generated {report['generated_at']})",
        f"rows: chat_replies={c['chat_replies']} outreach={c['outreach']} "
        f"skipped_unmeasurable={c['skipped_unmeasurable']} "
        f"feedback_rows={c['feedback_rows']} feedback_joined_in_window={c['feedback_joined_in_window']}",
    ]
    if c.get("feedback_readable") is False:
        out.append("feedback: UNREADABLE as orion_readonly (no SELECT on chat_response_feedback); "
                   "the thumbs/tone separation below is empty for that reason")
    for group, stats in report["groups"].items():
        out.append("")
        out.append(f"[{group}]  dial: median (p10..p90) frac_zero  flag")
        for name, s in stats.items():
            flag = s["degenerate"] or ""
            out.append(
                f"  {name:38s} {s['median']} ({s['p10']}..{s['p90']}) {s['fraction_zero']}  {flag}".rstrip()
            )
    for split, sep in report["separation"].items():
        out.append("")
        out.append(f"[{split}]  n_good={sep['n_good']} n_bad={sep['n_bad']}")
        if not sep["sufficient_n"]:
            out.append(f"  insufficient n (need >= {MIN_SEPARATION_N} per side); medians shown, no separation statistic")
        for name, s in sep["dials"].items():
            out.append(f"  {name:38s} good={s['good_median']} bad={s['bad_median']} cliffs_delta={s['cliffs_delta']}")
    weekly = report.get("contrast_not_by_week") or {}
    for group, rows in weekly.items():
        out.append("")
        out.append(
            f"[contrast_not_by_week:{group}]  replies > {report.get('weekly_min_chars')} chars; "
            "share with >=1 ', not X' | frames per 100 words | share with >=1 dash"
        )
        for r in rows:
            out.append(
                f"  {r['iso_week']} ({r['week']})  n={r['n']:4d}  "
                f"contrast={100 * r['share_with_contrast_not']:5.1f}%  "
                f"per100={r['contrast_not_per_100_words']:.3f}  "
                f"dash={100 * r['share_with_dash']:5.1f}%"
                + ("  (partial week)" if r.get("partial") else "")
            )
    if report.get("voice_habits_by_week"):
        out.extend(render_voice_habits(report["voice_habits_by_week"], report["voice_habits_min_chars"]))
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------- I/O


def _fetch(conn, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]


INSUFFICIENT_PRIVILEGE = "42501"


def _fetch_optional(conn, sql: str, params: Sequence[Any] = ()) -> tuple[List[Dict[str, Any]], bool]:
    """Like _fetch, but a table the read role may not SELECT gives ([], False) instead of
    killing the run (Orion, PR #4346 Q6: orion_readonly has no grant on chat_response_feedback).
    Any other error still raises."""
    try:
        return _fetch(conn, sql, params), True
    except Exception as exc:  # noqa: BLE001 - psycopg2 errors carry pgcode
        if getattr(exc, "pgcode", None) != INSUFFICIENT_PRIVILEGE:
            raise
        conn.rollback()
        return [], False


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--window-days", type=int, default=60)
    ap.add_argument("--weekly-min-chars", type=int, default=WEEKLY_MIN_CHARS)
    ap.add_argument("--out-dir", default="/tmp/tone-dial-baseline/")
    ap.add_argument(
        "--voice-habits",
        action="store_true",
        help="add the voice mirror's weekly table (source=hub_orion, > 200 chars, by served model)",
    )
    args = ap.parse_args(argv)

    from orion.db_readonly import open_readonly_connection

    conn = open_readonly_connection(_dsn(), connect_timeout=10, statement_timeout_ms=60_000)
    if conn is None:
        print("UNKNOWN: could not open a confirmed read-only DB session", file=sys.stderr)
        return 2
    try:
        history = _fetch(conn, SQL_HISTORY, (args.window_days,))
        feedback, feedback_readable = _fetch_optional(conn, SQL_FEEDBACK)
    finally:
        conn.close()

    report = build_report(
        history,
        feedback,
        window_days=args.window_days,
        weekly_min_chars=args.weekly_min_chars,
        voice_habits=args.voice_habits,
        feedback_readable=feedback_readable,
    )
    summary = render_summary(report)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline.json").write_text(json.dumps(report, indent=2, default=str))
    (out / "summary.txt").write_text(summary)
    print(summary, end="")
    print(f"wrote {out / 'baseline.json'} and {out / 'summary.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
