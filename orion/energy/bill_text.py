"""Read a Rocky Mountain Power bill's printed text into the EnergyBillActualV1 fields.

The result fills a form that a person checks; nothing here saves a bill. Two rules keep a wrong
read from looking right:

- A value the text states two ways (two periods, two totals) is left out, never picked.
- The charge lines are returned only when they add up to the printed total. One missed or
  misfiled line breaks the sum, so a partial read comes back blank instead of plausible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional

CHARGE_FIELDS = ("energy_charge", "customer_charge", "adjustments", "fees", "taxes", "credits")
REQUIRED_FIELDS = ("billing_period_start", "billing_period_end", "kwh_billed", "current_charges")
SUM_TOLERANCE_USD = 0.02

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DAY = rf"({_MON})\s+(\d{{1,2}})(?!\d)(?:,?\s+(\d{{4}}))?"
_PERIOD = re.compile(rf"\b{_DAY}\s*(?:to|through|-|–|—)\s*{_DAY}", re.IGNORECASE)
_FULL_DATE = rf"({_MON})\s+(\d{{1,2}}),?\s+(\d{{4}})"
_BILLING_DATE = re.compile(rf"billing date\W*{_FULL_DATE}", re.IGNORECASE)
_DUE_DATE = re.compile(rf"(?:due date|due by|due on)\W*{_FULL_DATE}", re.IGNORECASE)
# Two decimals exactly: a rate (0.098332) or a percent (1.17%) is not an amount.
_MONEY = re.compile(r"(?<![\d.,])(-?)\s*\$?\s*(-?)(\d{1,3}(?:,\d{3})+|\d+)\.(\d{2})(?![\d%])(?!\s*%)(-?)")
_KWH = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d+)\s*kwh\b", re.IGNORECASE)
_TOTAL_KWH = re.compile(r"\b(?:total|used)\b", re.IGNORECASE)
_TOTAL = re.compile(r"\b(?:total new charges|new charges|total current charges|current charges)\b", re.IGNORECASE)
_DUE = re.compile(r"\b(?:total amount due|amount due|total due)\b", re.IGNORECASE)
# First match wins, so "Energy Balancing Account" is an adjustment before "energy charge" is tried.
_LINES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("fees", re.compile(r"lifeline", re.IGNORECASE)),
    ("credits", re.compile(r"paperless", re.IGNORECASE)),
    ("taxes", re.compile(r"\btax\b", re.IGNORECASE)),
    ("adjustments", re.compile(
        r"renewable|energy balancing|deferral|efficiency services|electric vehicle|\bsch(?:edule)?\.?\s*9\d\b",
        re.IGNORECASE)),
    ("customer_charge", re.compile(r"customer charge|basic charge", re.IGNORECASE)),
    ("energy_charge", re.compile(r"energy charge|\bblock\s*\d", re.IGNORECASE)),
)


@dataclass(frozen=True)
class BillRead:
    fields: dict[str, Any] = field(default_factory=dict)
    missing: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


def charges_gap_usd(values: dict[str, Any]) -> Optional[float]:
    """Charge lines minus the total, or None when any line is absent (absent is unknown, not $0)."""
    lines = [values.get(name) for name in CHARGE_FIELDS]
    total = values.get("current_charges")
    if total is None or any(v is None for v in lines):
        return None
    return round(sum(float(v) for v in lines) - float(total), 2)


def _month(token: str) -> int:
    return _MONTHS.index(token[:3].lower()) + 1


def _date(month: str, day: str, year: int) -> Optional[date]:
    try:
        return date(year, _month(month), int(day))
    except ValueError:
        return None


def _amount(line: str) -> Optional[float]:
    found = list(_MONEY.finditer(line))
    if not found:
        return None
    lead, inner, whole, cents, trail = found[-1].groups()
    value = float(f"{whole.replace(',', '')}.{cents}")
    return -value if "-" in (lead + inner + trail) else value


def _period(text: str, billing_date: Optional[date]) -> Optional[tuple[date, date]]:
    found: set[tuple[date, date]] = set()
    for m1, d1, y1, m2, d2, y2 in _PERIOD.findall(text):
        if y2:
            end_year = int(y2)
        elif billing_date is not None:
            end_year = billing_date.year - (1 if _month(m2) > billing_date.month else 0)
        else:
            continue
        start_year = int(y1) if y1 else end_year - (1 if _month(m1) > _month(m2) else 0)
        start, end = _date(m1, d1, start_year), _date(m2, d2, end_year)
        if start and end and start < end:
            found.add((start, end))
    return found.pop() if len(found) == 1 else None


def _only(values: list[float]) -> Optional[float]:
    return values[0] if values and len(set(values)) == 1 else None


def read_bill_text(text: str) -> BillRead:
    out: dict[str, Any] = {}
    notes: list[str] = []
    billed = _BILLING_DATE.search(text)
    billing_date = _date(billed[1], billed[2], int(billed[3])) if billed else None
    period = _period(text, billing_date)
    if period:
        out["billing_period_start"], out["billing_period_end"] = (d.isoformat() for d in period)
    due = _DUE_DATE.search(text)
    due_date = _date(due[1], due[2], int(due[3])) if due else None
    if due_date:
        out["due_date"] = due_date.isoformat()

    totals: list[float] = []
    dues: list[float] = []
    sums: dict[str, float] = {}
    block_kwh = 0.0
    stated_kwh: list[float] = []
    for line in text.splitlines():
        amount = _amount(line)
        kwh = _KWH.search(line)
        if _TOTAL.search(line):
            if amount is not None:
                totals.append(amount)
            continue
        if _DUE.search(line):
            if amount is not None:
                dues.append(amount)
            continue
        name = next((n for n, pattern in _LINES if pattern.search(line)), None)
        if name is not None and amount is not None:
            sums[name] = round(sums.get(name, 0.0) + amount, 2)
            if name == "energy_charge" and kwh:
                block_kwh += float(kwh[1].replace(",", ""))
        elif kwh and _TOTAL_KWH.search(line):
            stated_kwh.append(float(kwh[1].replace(",", "")))

    total, amount_due = _only(totals), _only(dues)
    if total is not None:
        out["current_charges"] = total
    if amount_due is not None:
        out["amount_due"] = amount_due
    kwh_seen = stated_kwh + ([block_kwh] if block_kwh else [])
    kwh_billed = _only(kwh_seen)
    if kwh_billed is not None:
        out["kwh_billed"] = kwh_billed
    elif kwh_seen:
        notes.append("The bill's kWh figures did not agree with each other, so kWh is left blank.")

    if sums:
        # A line this bill does not print adds nothing to the sum, but stays unknown in the result.
        gap = None if total is None else round(sum(sums.values()) - total, 2)
        if gap is not None and abs(gap) <= SUM_TOLERANCE_USD:
            out.update(sums)
        else:
            notes.append("The charge lines found did not add up to the bill's total, so they are left blank.")
    return BillRead(
        fields=out,
        missing=tuple(n for n in (*REQUIRED_FIELDS, "taxes") if n not in out),
        notes=tuple(notes),
    )
