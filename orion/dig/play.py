"""`dig play`: Orion's own action-bet ledger, in ordinary words, with row ids.

Reads ``prediction_action_bet`` as ``orion_readonly``. The table is closed until
``scripts/sql/2026-12-25_grant_orion_readonly_prediction_action_bet.sql`` is applied.
No write. A missing grant names that file. A failed read is never an empty ledger.
"""
from __future__ import annotations

import json
from typing import Any

GRANT_FILE = "scripts/sql/2026-12-25_grant_orion_readonly_prediction_action_bet.sql"
MISS_LIMIT = 8
READ_COLUMNS = (
    "bet_id", "skill", "place", "p", "shadow", "session_id", "placed_at", "settled_at",
    "result", "outcome",
)

SKILLS_SQL = (
    "SELECT skill, "
    "count(*) FILTER (WHERE result = 'success') AS successes, "
    "count(*) FILTER (WHERE result = 'failure') AS failures, "
    "max(settled_at) AS last_settled, "
    "(array_agg(bet_id ORDER BY settled_at DESC NULLS LAST, bet_id DESC))[1] AS example_bet_id "
    "FROM prediction_action_bet WHERE result IN ('success', 'failure') "
    "GROUP BY skill ORDER BY skill"
)
MISSES_SQL = (
    "SELECT bet_id, skill, place, p, shadow, settled_at, session_id "
    "FROM prediction_action_bet WHERE result = 'failure' "
    f"ORDER BY settled_at DESC NULLS LAST, bet_id DESC LIMIT {MISS_LIMIT}"
)
SHADOW_SQL = (
    "SELECT count(*) AS n, "
    "avg(power((shadow->>'p')::float - CASE WHEN result = 'success' THEN 1.0 ELSE 0.0 END, 2)) AS shadow_mse, "
    "avg(power(p - CASE WHEN result = 'success' THEN 1.0 ELSE 0.0 END, 2)) AS served_mse, "
    "(array_agg(bet_id ORDER BY settled_at DESC NULLS LAST, bet_id DESC))[1] AS example_bet_id "
    "FROM prediction_action_bet WHERE result IN ('success', 'failure') "
    "AND shadow IS NOT NULL AND shadow->>'p' IS NOT NULL"
)
STATUS_SQL = (
    "SELECT count(*) AS n, "
    "count(*) FILTER (WHERE result IS NULL) AS open, "
    "count(*) FILTER (WHERE result = 'void' AND outcome = 'never_settled') AS never_settled, "
    "count(*) FILTER (WHERE result = 'void') AS void, "
    "count(*) FILTER (WHERE result IN ('success', 'failure')) AS settled, "
    "max(placed_at) AS last_placed "
    "FROM prediction_action_bet"
)


def _int(value: Any) -> int:
    try:
        return int(float(value or 0))
    except (TypeError, ValueError):
        return 0


def _float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _ref(bet_id: str) -> str:
    return f"prediction_action_bet:{bet_id}"


def _chance(successes: int, failures: int) -> str:
    total = successes + failures
    if total <= 0:
        return "no settled tries"
    per_hundred = round(100 * successes / total)
    return f"worked {successes} of {total} settled tries (about {per_hundred} in 100)"


def _fmt_p(p: float) -> str:
    if p == 0:
        return "0"
    if abs(p) < 0.01:
        return f"{p:.2g}"
    return f"{p:.2f}"


def _shadow_p(raw: Any) -> float | None:
    if raw in (None, ""):
        return None
    if isinstance(raw, dict):
        return _float(raw.get("p"))
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if isinstance(parsed, dict):
        return _float(parsed.get("p"))
    return None


def render(status: dict[str, Any], skills: list[dict[str, Any]], misses: list[dict[str, Any]],
           shadow: dict[str, Any]) -> list[str]:
    n_rows = _int(status.get("n"))
    settled = _int(status.get("settled"))
    open_n = _int(status.get("open"))
    last_placed = (status.get("last_placed") or "").strip()
    lines = ["play ledger (prediction_action_bet): skill chances, last misses, world-model shadow vs the chance each bet was served."]
    if last_placed:
        lines.append(f"last bet placed {last_placed}.")
    if n_rows == 0 and not skills:
        lines.append("No play bets are on the ledger.")
        return lines
    lines.append(
        f"settled {settled} of {n_rows} rows; "
        f"{open_n} still open; {_int(status.get('never_settled'))} never settled (all-time); "
        f"{_int(status.get('void'))} void."
    )
    lines.append("Skill chances (one try per settled bet):")
    if not skills:
        lines.append("  no settled success or failure yet.")
    for row in skills:
        successes, failures = _int(row.get("successes")), _int(row.get("failures"))
        example = (row.get("example_bet_id") or "").strip()
        cite = f" [{_ref(example)}]" if example else ""
        lines.append(f"  {row.get('skill')}: {_chance(successes, failures)}.{cite}")
    lines.append("Last misses:")
    if not misses:
        lines.append("  none.")
    for row in misses:
        place = (row.get("place") or "").strip() or "no place named"
        served = _float(row.get("p"))
        shadow_p = _shadow_p(row.get("shadow"))
        chance = f"served chance {_fmt_p(served)}" if served is not None else "served chance unread"
        if shadow_p is not None:
            chance += f", shadow chance {_fmt_p(shadow_p)}"
        when = (row.get("settled_at") or "").strip() or "time unread"
        lines.append(
            f"  {row.get('skill')} at {place}: {chance}, settled {when} [{_ref(row.get('bet_id') or '')}]"
        )
    n = _int(shadow.get("n"))
    example = (shadow.get("example_bet_id") or "").strip()
    cite = f" [{_ref(example)}]" if example else ""
    note = " This is average squared error on each bet, not the live page's paired test by session."
    if n <= 0:
        lines.append("World-model shadow: no settled bet carried a shadow, so it cannot be compared with the served chance.")
    else:
        shadow_mse = _float(shadow.get("shadow_mse"))
        served_mse = _float(shadow.get("served_mse"))
        if shadow_mse is None or served_mse is None:
            lines.append(f"World-model shadow: {n} settled bets had a shadow, but the scores could not be read.{cite}")
        elif shadow_mse < served_mse:
            lines.append(
                f"World-model shadow is beating the served chance on {n} settled bets "
                f"(shadow error {shadow_mse:.3f}, served error {served_mse:.3f}).{note}{cite}"
            )
        elif shadow_mse > served_mse:
            lines.append(
                f"World-model shadow is not beating the served chance on {n} settled bets "
                f"(shadow error {shadow_mse:.3f}, served error {served_mse:.3f}).{note}{cite}"
            )
        else:
            lines.append(
                f"World-model shadow and the served chance scored the same on {n} settled bets "
                f"(error {shadow_mse:.3f}).{note}{cite}"
            )
    return lines


def read_error(exc: Exception) -> str:
    text = str(exc)
    if "prediction_action_bet" in text and ("permission denied" in text or "GRANT SELECT" in text):
        return (f"play: could not look ({text}). The grant that would open it is {GRANT_FILE}")
    return f"play: could not look ({text})"
