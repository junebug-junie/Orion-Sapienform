"""Add a Rocky Mountain Power bill from the Orion Energy tab.

`POST /api/energy/bills/read` turns a PDF into form values and saves nothing (the PDF is not kept).
`POST /api/energy/bills` writes the checked values into orion-energy's bill inbox, the same JSON file
a hand drop makes, so orion-energy stays the only publisher of a bill. `GET /api/energy/bills` lists
the bills on file and the stretches no bill covers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional
from zoneinfo import ZoneInfo

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from orion.energy.bill_text import SUM_TOLERANCE_USD, BillRead, charges_gap_usd, read_bill_text
from orion.schemas.energy import ENERGY_BILL_ACTUAL_KIND, EnergyBillActualV1

from .energy_routes import _connect, _jsonable
from .settings import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/energy/bills", tags=["energy"])

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 12
# RMP's longest seen period is 37 days; past this a date is a typo.
MAX_PERIOD_DAYS = 70
# orion-energy lets a real read land this far from the scheduled day (README "Billing cycles").
READ_DAY_SLACK_DAYS = 10

_BILLS_SQL = """
SELECT billing_period_start, billing_period_end, kwh_billed, current_charges, taxes, due_date, retrieved_at
FROM energy_bill_actual ORDER BY billing_period_start DESC, retrieved_at DESC
"""
# A saved bill takes about a minute to reach the table. Until then it counts from here.
_LANDING_TTL = timedelta(minutes=10)
_landing: dict[date, dict[str, Any]] = {}
_save_lock = asyncio.Lock()
_pdf_lock = threading.Lock()
_CYCLE_SQL = "SELECT cycle_start FROM energy_stakes_snapshot ORDER BY as_of DESC LIMIT 1"


class BillSubmit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    billing_period_start: date
    billing_period_end: date
    kwh_billed: float = Field(gt=0, allow_inf_nan=False)
    current_charges: float = Field(allow_inf_nan=False)
    energy_charge: Optional[float] = Field(default=None, allow_inf_nan=False)
    customer_charge: Optional[float] = Field(default=None, allow_inf_nan=False)
    adjustments: Optional[float] = Field(default=None, allow_inf_nan=False)
    fees: Optional[float] = Field(default=None, allow_inf_nan=False)
    taxes: Optional[float] = Field(default=None, allow_inf_nan=False)
    credits: Optional[float] = Field(default=None, allow_inf_nan=False)
    amount_due: Optional[float] = Field(default=None, allow_inf_nan=False)
    due_date: Optional[date] = None
    # Asked for by a 409, never sent first: see _refuse_conflicts.
    replace: bool = False
    confirm_dates: bool = False


async def _bills_query() -> tuple[list[Mapping[str, Any]], Optional[date]]:
    conn = await _connect()
    try:
        return list(await conn.fetch(_BILLS_SQL)), await conn.fetchval(_CYCLE_SQL)
    finally:
        await conn.close()


def _today() -> date:
    return datetime.now(ZoneInfo(settings.HUB_ENERGY_TIMEZONE)).date()


def _newest_per_start(rows: list[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """A re-issued bill replaces the older one with the same start, as orion-energy treats it."""
    kept: dict[date, Mapping[str, Any]] = {}
    for row in rows:
        cur = kept.get(row["billing_period_start"])
        if cur is None or row["retrieved_at"] > cur["retrieved_at"]:
            kept[row["billing_period_start"]] = row
    return sorted(kept.values(), key=lambda r: r["billing_period_start"], reverse=True)


def uncovered_periods(bills: list[Mapping[str, Any]], cycle_start: Optional[date]) -> list[dict[str, Any]]:
    """Stretches between bills, and from the last bill to the running cycle, with no bill."""
    ordered = sorted(bills, key=lambda r: r["billing_period_start"])
    edges = [(a["billing_period_end"], b["billing_period_start"]) for a, b in zip(ordered, ordered[1:])]
    if ordered and cycle_start is not None:
        edges.append((ordered[-1]["billing_period_end"], cycle_start))
    return [
        {"start": lo.isoformat(), "end": hi.isoformat(), "bills": max(1, round((hi - lo).days / 30.4))}
        for lo, hi in edges
        if (hi - lo).days > READ_DAY_SLACK_DAYS
    ]


@router.get("")
async def api_energy_bills() -> dict[str, Any]:
    try:
        rows, cycle_start = await _bills_query()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Energy bills unavailable: %s", exc)
        return {"ok": False, "error": "energy_unavailable", "bills": [], "missing": []}
    bills = _newest_per_start(rows)
    return {"ok": True, "bills": [_jsonable(b) for b in bills], "missing": uncovered_periods(bills, cycle_start)}


def _read_pdf(data: bytes) -> Optional[BillRead]:
    """None when the PDF holds no text."""
    # pdfium, not pypdf: a bill printed to PDF from a browser spaces out every letter in pypdf's text.
    import pypdfium2

    with _pdf_lock:  # pdfium is not thread-safe
        pdf = pypdfium2.PdfDocument(data)
        try:
            pages = range(min(len(pdf), MAX_PDF_PAGES))
            text = "\n".join(pdf[i].get_textpage().get_text_bounded() for i in pages)
        finally:
            pdf.close()
    return read_bill_text(text) if text.strip() else None


@router.post("/read")
async def api_energy_bill_read(file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read(MAX_PDF_BYTES + 1)
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(413, "That file is over 10 MB.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(415, "That file is not a PDF.")
    try:
        read = await asyncio.to_thread(_read_pdf, data)
    except Exception as exc:  # noqa: BLE001 -- a damaged or locked PDF is the user's to replace
        logger.warning("energy_bill_pdf_unreadable error=%s", type(exc).__name__)
        raise HTTPException(422, "That PDF could not be opened. Type the bill in instead.") from exc
    if read is None:
        raise HTTPException(422, "That PDF has no text in it (a scan or photo). Type the bill in instead.")
    # Field names only: the bill's text and amounts stay out of the log.
    logger.info("energy_bill_pdf_read found=%s missing=%s", sorted(read.fields), list(read.missing))
    return {"fields": read.fields, "missing": list(read.missing), "notes": list(read.notes)}


def _refuse_bad_bill(bill: BillSubmit) -> None:
    days = (bill.billing_period_end - bill.billing_period_start).days
    if days <= 0:
        raise HTTPException(422, "The end date must be after the start date.")
    if days > MAX_PERIOD_DAYS:
        raise HTTPException(422, f"That period is {days} days long. Check the dates.")
    if bill.billing_period_end > _today():
        raise HTTPException(422, "The end date is in the future.")
    gap = charges_gap_usd(bill.model_dump())
    if gap is not None and abs(gap) > SUM_TOLERANCE_USD:
        raise HTTPException(422, f"The charge lines and the total differ by ${abs(gap):.2f}. Check them against the bill.")


def _refuse_conflicts(bill: BillSubmit, on_file: list[Mapping[str, Any]]) -> None:
    same_start = joins = False
    for row in on_file:
        start, end = row["billing_period_start"], row["billing_period_end"]
        joins = joins or end == bill.billing_period_start or start == bill.billing_period_end
        if start == bill.billing_period_start:
            same_start = True
            if not bill.replace:
                raise HTTPException(409, {"code": "replace", "message": f"A bill starting {start} is already on file."})
        elif start < bill.billing_period_end and bill.billing_period_start < end:
            raise HTTPException(422, f"Those dates overlap the bill for {start} to {end}.")
    if on_file and not same_start and not joins and not bill.confirm_dates:
        # A bill is replaced by its start date, so a wrong start cannot be corrected from this page.
        days = (bill.billing_period_end - bill.billing_period_start).days
        raise HTTPException(409, {"code": "confirm_dates", "message": (
            f"{bill.billing_period_start} to {bill.billing_period_end} ({days} days) does not start where another bill "
            "ends. That is fine if a bill in between is still missing. A wrong start date can't be fixed here later.")})


def _with_landing(rows: list[Mapping[str, Any]], now: datetime) -> list[Mapping[str, Any]]:
    for start in [s for s, r in _landing.items() if now - r["retrieved_at"] > _LANDING_TTL]:
        del _landing[start]
    return _newest_per_start([*rows, *_landing.values()])


def _drop(inbox: Path, name: str, payload: dict[str, Any]) -> None:
    # orion-energy scans *.json only, so it never sees the half-written file.
    part = inbox / f".{name}.{uuid.uuid4().hex}.part"
    try:
        # An unread older copy of this bill would be scanned together with the new one.
        for old in inbox.glob(name.partition("-to-")[0] + "-to-*.json"):
            old.unlink(missing_ok=True)
        part.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        part.rename(inbox / name)
    finally:
        part.unlink(missing_ok=True)


@router.post("")
async def api_energy_bill_save(bill: BillSubmit) -> dict[str, Any]:
    _refuse_bad_bill(bill)
    inbox = Path(settings.HUB_ENERGY_BILL_INBOX_DIR)
    if not inbox.is_dir():
        # Never create it: without the mount the bill would land inside this container and vanish.
        logger.error("energy_bill_inbox_not_mounted path=%s", inbox)
        raise HTTPException(503, "The bill folder is not connected to Hub, so nothing was saved.")
    async with _save_lock:
        try:
            rows, _ = await _bills_query()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Energy bills unavailable: %s", exc)
            raise HTTPException(503, "The bills on file could not be checked, so nothing was saved.") from exc
        # A hand-dropped file read in the same scan gets the same stamp, and then only file order would say
        # which bill is newer.
        if any(not p.name.startswith("hub-bill-") for p in inbox.glob("*.json")):
            raise HTTPException(409, "Another bill file is waiting to be read. Nothing was saved. Try again in a minute.")
        # The file's stamp drops fractions of a second, so the stored retrieved_at can read just before now.
        submitted_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        _refuse_conflicts(bill, _with_landing(rows, submitted_at))
        payload = bill.model_dump(mode="json", exclude={"replace", "confirm_dates"}, exclude_none=True)
        EnergyBillActualV1.model_validate({**payload, "source": "file_drop", "retrieved_at": submitted_at})
        name = f"hub-bill-{bill.billing_period_start}-to-{bill.billing_period_end}.json"
        try:
            await asyncio.to_thread(_drop, inbox, name, {"kind": ENERGY_BILL_ACTUAL_KIND, **payload})
        except OSError as exc:
            logger.error("energy_bill_drop_failed error=%s", type(exc).__name__)
            raise HTTPException(503, "The bill could not be written, so nothing was saved.") from exc
        _landing[bill.billing_period_start] = {
            "billing_period_start": bill.billing_period_start, "billing_period_end": bill.billing_period_end,
            "retrieved_at": submitted_at,
        }
    logger.info("energy_bill_dropped file=%s", name)
    return {"ok": True, "file": name, "submitted_at": submitted_at.isoformat().replace("+00:00", "Z")}
