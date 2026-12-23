"""Adding a power bill from the Orion Energy tab: PDF read, checks, the inbox file, missing bills."""

from __future__ import annotations

import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]
for _key, _val in (
    ("CHANNEL_VOICE_TRANSCRIPT", "orion:voice:transcript"),
    ("CHANNEL_VOICE_LLM", "orion:voice:llm"),
    ("CHANNEL_VOICE_TTS", "orion:voice:tts"),
    ("CHANNEL_COLLAPSE_INTAKE", "orion:collapse:intake"),
    ("CHANNEL_COLLAPSE_TRIAGE", "orion:collapse:triage"),
):
    os.environ.setdefault(_key, _val)


def _ensure_hub_scripts_import_path() -> None:
    for key in list(sys.modules):
        if key in ("scripts", "app") or key.startswith(("scripts.", "app.")):
            del sys.modules[key]
    for path in (str(REPO_ROOT), str(HUB_ROOT)):
        while path in sys.path:
            sys.path.remove(path)
    sys.path[:0] = [str(HUB_ROOT), str(REPO_ROOT)]


_ensure_hub_scripts_import_path()

from scripts import energy_bill_routes as routes  # noqa: E402

ON_FILE = [
    {"billing_period_start": date(2026, 9, 18), "billing_period_end": date(2026, 10, 19), "kwh_billed": 3106.0,
     "current_charges": 427.39, "taxes": 18.01, "due_date": None, "retrieved_at": datetime(2026, 10, 22, tzinfo=timezone.utc)},
    {"billing_period_start": date(2026, 8, 12), "billing_period_end": date(2026, 9, 18), "kwh_billed": 3772.0,
     "current_charges": 554.99, "taxes": 23.38, "due_date": None, "retrieved_at": datetime(2026, 9, 28, tzinfo=timezone.utc)},
]
NOVEMBER = {"billing_period_start": "2026-10-19", "billing_period_end": "2026-11-18", "kwh_billed": 2800,
            "current_charges": 360.0, "taxes": 15.0}


@pytest.fixture
def client(tmp_path, monkeypatch):
    async def bills():
        return ON_FILE, date(2026, 12, 18)

    monkeypatch.setattr(routes, "_bills_query", bills)
    monkeypatch.setattr(routes, "_today", lambda: date(2026, 12, 22))
    monkeypatch.setattr(routes.settings, "HUB_ENERGY_BILL_INBOX_DIR", str(tmp_path), raising=False)
    routes._landing.clear()
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app)


def _pdf(lines: list[str]) -> bytes:
    text = " T* ".join("(" + line.replace("(", "\\(").replace(")", "\\)") + ") Tj" for line in lines)
    stream = f"BT /F1 10 Tf 12 TL 40 800 Td {text} ET".encode()
    objects = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
               b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 600 850]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
               b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream),
               b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj%s\nendobj\n" % (i, body)
    xref = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % xref


def _read(client, data: bytes):
    return client.post("/api/energy/bills/read", files={"file": ("bill.pdf", data, "application/pdf")})


def test_list_names_the_stretch_with_no_bill(client) -> None:
    body = client.get("/api/energy/bills").json()
    assert [b["billing_period_start"] for b in body["bills"]] == ["2026-09-18", "2026-08-12"]
    assert body["missing"] == [{"start": "2026-10-19", "end": "2026-12-18", "bills": 2}]


def test_pdf_fills_fields_and_saves_nothing(client, tmp_path) -> None:
    res = _read(client, _pdf(["Service Sep 18, 2026 to Oct 19, 2026", "Total usage 3,106 kWh", "Total New Charges $427.39"]))
    assert res.status_code == 200, res.text
    assert res.json()["fields"] == {"billing_period_start": "2026-09-18", "billing_period_end": "2026-10-19",
                                    "kwh_billed": 3106.0, "current_charges": 427.39}
    assert res.json()["missing"] == ["taxes"]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("data,status", [(b"<html>", 415), (b"%PDF-1.4 broken", 422), (_pdf([]), 422)])
def test_unreadable_uploads_are_refused(client, data, status) -> None:
    assert _read(client, data).status_code == status


def test_saved_bill_is_the_file_orion_energy_reads(client, tmp_path) -> None:
    res = client.post("/api/energy/bills", json=NOVEMBER)
    assert res.status_code == 200, res.text
    [path] = list(tmp_path.iterdir())
    assert path.name == res.json()["file"] == "hub-bill-2026-10-19-to-2026-11-18.json"
    import importlib.util

    pkg = REPO_ROOT / "services/orion-energy/app"
    spec = importlib.util.spec_from_file_location("energy_app", pkg / "__init__.py", submodule_search_locations=[str(pkg)])
    sys.modules["energy_app"] = importlib.util.module_from_spec(spec)
    from energy_app.bills import scan_bills

    [bill] = scan_bills(tmp_path, tmp_path / "processed", now=datetime(2026, 12, 22, tzinfo=timezone.utc))
    assert (bill.kwh_billed, bill.taxes, bill.energy_charge) == (2800, 15.0, None)


@pytest.mark.parametrize("change,status", [
    ({"billing_period_end": "2026-10-19"}, 422),
    ({"billing_period_end": "2027-01-18"}, 422),
    ({"billing_period_end": "2026-12-25", "billing_period_start": "2026-11-20"}, 422),
    ({"billing_period_start": "2026-10-10"}, 422),
    ({"billing_period_start": "2026-10-29"}, 409),
    ({"billing_period_start": "2026-09-18", "billing_period_end": "2026-10-19"}, 409),
    ({"energy_charge": 300, "customer_charge": 12, "adjustments": 30, "fees": 0.16, "credits": -0.5}, 422),
    ({"kwh_billed": 0}, 422),
])
def test_bad_bills_are_refused_and_nothing_is_written(client, tmp_path, change, status) -> None:
    assert client.post("/api/energy/bills", json={**NOVEMBER, **change}).status_code == status
    assert list(tmp_path.iterdir()) == []


def test_a_bill_on_file_is_replaced_only_when_asked(client, tmp_path) -> None:
    again = {**NOVEMBER, "billing_period_start": "2026-09-18", "billing_period_end": "2026-10-19", "replace": True}
    assert client.post("/api/energy/bills", json=again).status_code == 200
    assert len(list(tmp_path.iterdir())) == 1


def test_missing_mount_saves_nothing_and_says_so(client, tmp_path, monkeypatch) -> None:
    gone = tmp_path / "gone"
    monkeypatch.setattr(routes.settings, "HUB_ENERGY_BILL_INBOX_DIR", str(gone), raising=False)
    res = client.post("/api/energy/bills", json=NOVEMBER)
    assert res.status_code == 503 and "nothing was saved" in res.json()["detail"]
    assert not gone.exists()


def test_a_bill_after_a_missing_one_saves_once_confirmed(client) -> None:
    december = {**NOVEMBER, "billing_period_start": "2026-11-18", "billing_period_end": "2026-12-18"}
    res = client.post("/api/energy/bills", json=december)
    assert res.status_code == 409 and res.json()["detail"]["code"] == "confirm_dates"
    assert client.post("/api/energy/bills", json={**december, "confirm_dates": True}).status_code == 200
    assert client.post("/api/energy/bills", json=NOVEMBER).status_code == 200


def test_a_bill_still_on_its_way_counts_as_on_file(client, tmp_path) -> None:
    assert client.post("/api/energy/bills", json=NOVEMBER).status_code == 200
    again = client.post("/api/energy/bills", json={**NOVEMBER, "kwh_billed": 5})
    assert again.status_code == 409 and again.json()["detail"]["code"] == "replace"
    fixed = {**NOVEMBER, "billing_period_end": "2026-11-17", "replace": True}
    assert client.post("/api/energy/bills", json=fixed).status_code == 200
    assert [p.name for p in tmp_path.iterdir()] == ["hub-bill-2026-10-19-to-2026-11-17.json"]


def test_a_hand_dropped_file_still_waiting_blocks_the_save(client, tmp_path) -> None:
    waiting = tmp_path / "bill-2026-11-19.json"
    waiting.write_text("{}")
    res = client.post("/api/energy/bills", json=NOVEMBER)
    assert res.status_code == 409 and "Try again" in res.json()["detail"]
    assert list(tmp_path.iterdir()) == [waiting]
    waiting.unlink()
    assert client.post("/api/energy/bills", json=NOVEMBER).status_code == 200
