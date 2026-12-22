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
# The meter row: "<meter> Oct 19, 2026 Nov 18, 2026 30 19405 21978 1.0 2,573 kwh". It prints the days
# too, so the two dates check themselves.
_METER_ROW = re.compile(rf"{_FULL_DATE} {_FULL_DATE} (\d{{1,3}}) .*?(?<![\d.,])(\d{{1,3}}(?:,\d{{3}})+|\d+) kwh\b", re.IGNORECASE)
# A rider whose rate changed prints its name alone, then one "for 25 day(s) ..." line per rate.
_CONTINUED = re.compile(r"^ ?for \d+ day", re.IGNORECASE)
_BILLING_DATE = re.compile(rf"billing date\W*{_FULL_DATE}", re.IGNORECASE)
_DUE_DATE = re.compile(rf"(?:due date|due by|due on)\W*{_FULL_DATE}", re.IGNORECASE)
# Two decimals exactly: a rate (0.098332) or a percent (1.17%) is not an amount.
# No open-ended \\s* here: on a long run of spaces it takes minutes and holds the whole process.
# A minus counts only when it touches the number; "(1.86)", "1.86-" and "1.86 CR" are negative too.
_MONEY = re.compile(
    r"(?<![\w.,])(\(?-?)\$?(-?)(\d{1,3}(?:,\d{3})+|\d+)\.(\d{2})(?![\d%])(?! %)(-|\)| ?CR\b)?", re.IGNORECASE)
_SPACES = re.compile(r"[^\S\n]+")
MAX_TEXT_CHARS = 200_000
# A rider's own dates ("Sep 18 to Sep 23") are not the billing period.
MIN_PERIOD_DAYS = 20
_KWH = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d+)\s*kwh\b", re.IGNORECASE)
_TOTAL_KWH = re.compile(r"\b(?:total|used)\b", re.IGNORECASE)
_NOT_THIS_BILL = re.compile(r"\b(?:average|avg|per day|daily|last|previous|prior)\b", re.IGNORECASE)
_TOTAL = re.compile(r"\b(?:total new charges|new charges|total current charges|current charges)\b", re.IGNORECASE)
_DUE = re.compile(r"\b(?:total amount due|amount due|total due)\b", re.IGNORECASE)
# First match wins, so "Energy Balancing Account" is an adjustment before "energy charge" is tried.
_LINES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("fees", re.compile(r"lifeline|late payment charge", re.IGNORECASE)),
    ("credits", re.compile(r"paperless bill credit", re.IGNORECASE)),
    ("taxes", re.compile(r"\btax\b", re.IGNORECASE)),
    ("adjustments", re.compile(
        r"renewable|energy balancing|deferral|efficiency services|elec(?:tric)? vehicle|\bsch(?:edule)?\.?\s*9\d\b",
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


def _amounts(line: str) -> list[float]:
    out = []
    for lead, inner, whole, cents, trail in _MONEY.findall(line):
        value = float(f"{whole.replace(',', '')}.{cents}")
        negative = "-" in lead + inner or trail == "-" or trail.strip().upper() == "CR" or ("(" in lead and trail == ")")
        out.append(-value if negative else value)
    return out


def _kwhs(line: str) -> list[float]:
    return [float(n.replace(",", "")) for n in _KWH.findall(line)]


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
        if start and end and (end - start).days >= MIN_PERIOD_DAYS:
            found.add((start, end))
    return found.pop() if len(found) == 1 else None


def _meter_rows(text: str) -> list[tuple[date, date, float]]:
    out = []
    for m1, d1, y1, m2, d2, y2, days, kwh in _METER_ROW.findall(text):
        start, end = _date(m1, d1, int(y1)), _date(m2, d2, int(y2))
        if start and end and (end - start).days == int(days):
            out.append((start, end, float(kwh.replace(",", ""))))
    return out


def _only(values: list[float]) -> Optional[float]:
    return values[0] if values and len(set(values)) == 1 else None


def read_bill_text(text: str) -> BillRead:
    text = _SPACES.sub(" ", text[:MAX_TEXT_CHARS])
    out: dict[str, Any] = {}
    notes: list[str] = []
    billed = _BILLING_DATE.search(text)
    billing_date = _date(billed[1], billed[2], int(billed[3])) if billed else None
    rows = _meter_rows(text)
    # Two meter rows (a swapped meter) are not one reading: leave the period and kWh to the person.
    period = rows[0][:2] if len(rows) == 1 else None if rows else _period(text, billing_date)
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
    stated_kwh: list[float] = [kwh for _, _, kwh in rows]
    previous: Optional[str] = None
    for line in text.splitlines():
        amounts, kwhs = _amounts(line), _kwhs(line)
        # Every figure on the line counts, so a line with two different ones settles nothing.
        if _TOTAL.search(line):
            totals.extend(amounts)
            continue
        if _DUE.search(line):
            dues.extend(amounts)
            continue
        name = next((n for n, pattern in _LINES if pattern.search(line)), None)
        if name is None and _CONTINUED.match(line):
            name = previous
        previous = name
        if name is not None and amounts:
            sums[name] = round(sums.get(name, 0.0) + amounts[-1], 2)
            if name == "energy_charge" and kwhs:
                block_kwh += kwhs[0]
        elif kwhs and _TOTAL_KWH.search(line) and not _NOT_THIS_BILL.search(line):
            stated_kwh.extend(kwhs)

    total, amount_due = _only(totals), _only(dues)
    if total is not None:
        out["current_charges"] = total
    if amount_due is not None:
        out["amount_due"] = amount_due
    # A line this bill does not print adds nothing to the sum, but stays unknown in the result.
    adds_up = bool(sums) and total is not None and abs(round(sum(sums.values()) - total, 2)) <= SUM_TOLERANCE_USD
    # Block kWh is whole only when the charges are: a missed second block also breaks the sum.
    kwh_seen = stated_kwh + ([block_kwh] if block_kwh and adds_up else [])
    kwh_billed = _only(kwh_seen)
    if kwh_billed is not None:
        out["kwh_billed"] = kwh_billed
    elif kwh_seen:
        notes.append("The bill's kWh figures did not agree with each other, so kWh is left blank.")

    if adds_up:
        out.update(sums)
    elif sums:
        notes.append("The charge lines found did not add up to a clear total, so they are left blank.")
    return BillRead(
        fields=out,
        missing=tuple(n for n in (*REQUIRED_FIELDS, "taxes") if n not in out),
        notes=tuple(notes),
    )
