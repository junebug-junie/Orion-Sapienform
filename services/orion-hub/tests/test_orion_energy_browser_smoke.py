"""Browser smoke for the Orion Energy tab: the REAL static/orion-energy.html + static/js/orion-energy.js
in Chromium, with the API aggregated by the real energy_routes from synthetic hourly rows.

Covers the interactions that broke: every time-frame button must change the tiles (whole-window totals
read the same from Week to Year), the RMP-cost chart draws bars, and both by-source charts' tooltips
show kWh and $ side by side.

Set ORION_ENERGY_SMOKE_SHOT=<path.png> to keep a full-page screenshot."""
from __future__ import annotations

import ast
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

import pytest

HUB = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 15, 3, 30, tzinfo=timezone.utc)
ORION_START = datetime(2026, 9, 22, tzinfo=timezone.utc)
RMP_END = NOW.replace(minute=0) - timedelta(hours=42)  # RMP runs late


def _aggregate():
    """The pure functions of energy_routes.py without importing the Hub (this CI job installs only pytest)."""
    tree = ast.parse((HUB / "scripts/energy_routes.py").read_text(encoding="utf-8"))
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and not n.decorator_list)
            or (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id in {"_DEFAULT_PERIODS", "_SOURCE_ORDER", "_COOLING", "_SHARE_MIN_COVERED_SEC",
                                       "_RETIRED_FROM", "_SILENT_AFTER_HOURS", "_ROLLUP_SLACK"})]
    future = ast.parse("from __future__ import annotations").body
    space = {"date": date, "datetime": datetime, "timedelta": timedelta, "timezone": timezone, "ZoneInfo": ZoneInfo,
             "Any": Any, "Iterable": Iterable, "Mapping": Mapping, "Optional": Optional}
    exec(compile(ast.Module(body=future + keep, type_ignores=[]), "energy_routes.py", "exec"), space)
    return space


def _payload(space, grain: str, circe_stops: datetime = NOW) -> dict:
    orion_rows, house_rows, price_rows = [], [], []
    hour = ORION_START
    while hour < NOW:
        for source, kwh in (("athena", 0.5), ("circe", 0.9), ("cooling", 0.1)):
            if source == "circe" and hour >= circe_stops:
                continue
            orion_rows.append({"hour_start": hour, "source": source, "kwh": kwh, "covered_sec": 3600.0})
        if hour < RMP_END:
            house_rows.append({"hour_start": hour, "kwh": 3.0})
            price_rows.append({"hour_start": hour, "usd": 0.36, "marginal_usd_per_kwh": 0.12})
        hour += timedelta(hours=1)
    return space["aggregate_orion_energy"](
        orion_rows=orion_rows, house_rows=house_rows, price_rows=price_rows, grain=grain,
        periods=space["_DEFAULT_PERIODS"][grain], tz=ZoneInfo("America/Denver"), now=NOW,
        source_spans=[{"source": s, "first_hour": ORION_START,
                       "last_hour": (circe_stops if s == "circe" else NOW) - timedelta(hours=1)}
                      for s in ("athena", "circe", "cooling")])


def test_time_frame_buttons_cost_chart_and_side_by_side_tooltips():
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    space = _aggregate()
    asked: list[str] = []
    circe_stops = [NOW]

    def handle(route):
        url = urlparse(route.request.url)
        if url.path == "/api/energy/orion":
            grain = parse_qs(url.query)["grain"][0]
            asked.append(grain)
            return route.fulfill(body=json.dumps(_payload(space, grain, circe_stops[0])), content_type="application/json")
        files = {"/static/orion-energy.html": "text/html", "/static/js/orion-energy.js": "application/javascript"}
        if url.path in files:
            return route.fulfill(body=(HUB / url.path.lstrip("/")).read_text(encoding="utf-8"), content_type=files[url.path])
        return route.fulfill(status=404, body="")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1300, "height": 1500})
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("http://hub.test/**", handle)
        page.goto("http://hub.test/static/orion-energy.html?v=t")
        page.wait_for_selector("#oeKwhChart svg")

        tiles: dict[str, str] = {}
        # RMP is 42 h behind, so each time frame has one right period: wait for its name, not a timer.
        period = {"hour": "Dec 13 1am", "day": "Sat Dec 12", "week": "Week of Nov 30", "month": "Nov 2026, the last full month",
                  "quarter": "Q4 2026, not a full quarter: both meters cover only Oct 1 to Dec 13",
                  "year": "2026, not a full year: both meters cover only Sep 21 to Dec 13"}

        def click(grain: str) -> None:
            page.click(f'[data-grain="{grain}"]')
            page.wait_for_function("t => document.getElementById('oePeriod').textContent.startsWith(t)",
                                   arg=f"Tiles show {period[grain]}", timeout=5000)

        for grain in ("hour", "day", "week", "month", "quarter", "year"):
            click(grain)
            assert page.get_attribute(f'[data-grain="{grain}"]', "aria-pressed") == "true"
            tiles[grain] = page.inner_text("#oeOrionKwh")
            assert page.locator("#oeUsdChart path").count() > 0, grain
        assert asked[1:] == ["hour", "day", "week", "month", "quarter", "year"]
        assert len(set(tiles.values())) == 6, tiles  # the bug: Week..Year all said the same number

        click("month")
        assert page.inner_text("#oeSoFar").startswith("Dec 2026 so far: Orion $")
        assert page.locator("#oeKwhChart .hit").count() == 4  # Sep..Dec: empty months before are trimmed
        for chart in ("#oeKwhChart", "#oeUsdChart"):
            page.locator(f"{chart} .hit").nth(2).hover()  # Nov: every hour priced
            tip = page.inner_text("#oeTooltip").split("\n")
            assert tip[0] == "Nov 2026"
            i = tip.index("circe")
            assert tip[i + 1].replace(",", "").replace(".", "").isdigit() and tip[i + 2].startswith("$"), tip
            i = tip.index("House (RMP meter)")
            assert tip[i + 2].startswith("$"), tip
        page.locator("#oeUsdChart .hit").nth(3).hover()  # Dec: RMP has not priced the newest hours
        tip = page.inner_text("#oeTooltip").split("\n")
        assert tip[tip.index("Orion total") + 2].startswith("≥$"), tip
        assert page.inner_text("#oeStatus") == ""

        click("day")  # the newest days have no RMP price: marked, not an empty "$0"
        assert page.locator("#oeUsdChart .unpriced").count() > 0
        assert page.locator("#oeKwhChart .unpriced").count() == 0
        assert "not $0" in page.inner_text("#oeUsdLegend")

        circe_stops[0] = datetime(2026, 12, 13, 9, tzinfo=timezone.utc)
        click("month")
        page.wait_for_function("() => document.getElementById('oeStatus').textContent.includes('circe')", timeout=5000)
        assert "No whole-month estimate" in page.inner_text("#oeSoFar")
        assert "At this pace" not in page.inner_text("#oeSoFar")
        if os.environ.get("ORION_ENERGY_SMOKE_SHOT"):
            page.screenshot(path=os.environ["ORION_ENERGY_SMOKE_SHOT"], full_page=True)
        assert errors == [], errors
        browser.close()


def test_a_pdf_fills_the_form_and_save_puts_the_bill_on_file():
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    on_file: list[dict] = []
    saved: list[dict] = []

    def handle(route):
        path, method = urlparse(route.request.url).path, route.request.method
        if path == "/api/energy/bills" and method == "GET":
            missing = [] if on_file else [{"start": "2026-10-19", "end": "2026-11-18", "bills": 1}]
            return route.fulfill(json={"ok": True, "bills": on_file, "missing": missing})
        if path == "/api/energy/bills/read":
            return route.fulfill(json={"fields": {"billing_period_start": "2026-10-19", "billing_period_end": "2026-11-18",
                                                  "current_charges": 360.0}, "missing": ["kwh_billed", "taxes"], "notes": []})
        if path == "/api/energy/bills":
            body = json.loads(route.request.post_data)
            saved.append(body)
            on_file.append({**body, "retrieved_at": "2026-12-22T10:00:40Z"})
            return route.fulfill(json={"ok": True, "file": "x.json", "submitted_at": "2026-12-22T10:00:00Z"})
        if path == "/api/energy/orion":
            return route.fulfill(json={"ok": False})
        source = HUB / path.lstrip("/")
        if path.startswith("/static/") and source.is_file():
            kind = "text/html" if path.endswith(".html") else "application/javascript"
            return route.fulfill(body=source.read_text(encoding="utf-8"), content_type=kind)
        return route.fulfill(status=404, body="")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.route("http://hub.test/**", handle)
        page.goto("http://hub.test/static/orion-energy.html?v=t")
        page.wait_for_function("() => document.getElementById('oeBillMissing').textContent.includes('Nov 18, 2026')")
        page.set_input_files("#oeBillPdf", {"name": "b.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4"})
        page.wait_for_function("() => document.getElementById('oeBillMsg').textContent.includes('Not found: kWh billed, Taxes')")
        assert saved == []
        page.click("#oeBillSave")
        assert "Still needed: kWh billed" in page.inner_text("#oeBillMsg") and saved == []
        page.fill('[name="kwh_billed"]', "2800")
        page.click("#oeBillSave")
        page.wait_for_function("() => document.getElementById('oeBillWait').textContent === 'Bill for Oct 19, 2026 to Nov 18, 2026: saved and on file.'")
        assert saved == [{"billing_period_start": "2026-10-19", "billing_period_end": "2026-11-18",
                          "current_charges": 360, "kwh_billed": 2800}]
        assert "$360.00" in page.inner_text("#oeBillList") and page.inner_text("#oeBillMissing") == ""
        browser.close()


def test_a_bill_that_never_reaches_the_table_is_never_called_saved():
    """What a wrong mount looks like: Hub accepts the bill and no row ever appears."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    def handle(route):
        path, method = urlparse(route.request.url).path, route.request.method
        if path == "/api/energy/bills" and method == "POST":
            return route.fulfill(json={"ok": True, "file": "x.json", "submitted_at": "2026-12-22T10:00:00Z"})
        if path == "/api/energy/bills":
            return route.fulfill(json={"ok": True, "bills": [], "missing": []})
        source = HUB / path.lstrip("/")
        if path.startswith("/static/") and source.is_file():
            kind = "text/html" if path.endswith(".html") else "application/javascript"
            return route.fulfill(body=source.read_text(encoding="utf-8"), content_type=kind)
        return route.fulfill(status=404, body="")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.clock.install()
        page.route("http://hub.test/**", handle)
        page.goto("http://hub.test/static/orion-energy.html?v=t")
        page.wait_for_selector('[name="kwh_billed"]', state="attached")
        page.click("#oeBillType")
        for name, value in (("billing_period_start", "2026-10-19"), ("billing_period_end", "2026-11-18"),
                            ("kwh_billed", "2573"), ("current_charges", "338.78")):
            page.fill(f'[name="{name}"]', value)
        with page.expect_response(lambda r: r.request.method == "GET" and r.url.endswith("/api/energy/bills")):
            page.click("#oeBillSave")
        assert "handed over. It shows up below" in page.inner_text("#oeBillWait")
        page.wait_for_timeout(200)  # let that first look finish and set its next one
        page.clock.fast_forward(181_000)
        page.wait_for_selector("#oeBillWait.text-red-400")
        text = page.inner_text("#oeBillWait")
        assert "not on file after 3 minutes" in text and "saved" not in text
        browser.close()
