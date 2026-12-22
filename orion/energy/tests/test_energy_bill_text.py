"""Bill text -> form fields. The layout is SYNTHETIC: amounts and line names come from the two real
bills (see test_energy_tariff.py), but no real bill's text was available when this was written."""
from __future__ import annotations

import time

import pytest

from orion.energy.bill_text import charges_gap_usd, read_bill_text

BILL = """Billing Date: Oct 20, 2026   Due Date: Nov 15, 2026
Service period Sep 18, 2026 to Oct 19, 2026   31 days
Total usage 3,106 kWh
Energy Charge - Block 1 for 400 kWh at 9.1405 cents 36.56
Energy Charge - Block 2 for 2,706 kWh at 11.6427 cents 315.05
Customer Charge - Single Phase 12.00
Renewable Energy Adjustment -0.53% -1.86
Energy Balancing Account 7.63% 26.83
Schedule 92 Deferral for 6 day(s) 1.17% 0.82
Schedule 92 Deferral for 25 day(s) 1.78% 5.22
Customer Efficiency Services 3.84% 14.46
Electric Vehicle Infrastructure 0.17% 0.64
Home Electric Lifeline Program 0.16
Utah Sales Tax 4.40% 18.01
Paperless Bill Credit -0.50
Total New Charges $427.39
Total Amount Due $427.39
"""


def test_reads_every_field_when_the_lines_add_up() -> None:
    read = read_bill_text(BILL)
    assert read.fields == {
        "billing_period_start": "2026-09-18", "billing_period_end": "2026-10-19", "due_date": "2026-11-15",
        "kwh_billed": 3106.0, "current_charges": 427.39, "amount_due": 427.39, "energy_charge": 351.61,
        "customer_charge": 12.0, "adjustments": 46.11, "fees": 0.16, "taxes": 18.01, "credits": -0.5,
    }
    assert read.missing == () and read.notes == ()
    assert charges_gap_usd(read.fields) == 0


def test_a_lost_line_blanks_the_charges_instead_of_guessing() -> None:
    read = read_bill_text(BILL.replace("Customer Efficiency Services", "Some New Rider"))
    assert "taxes" in read.missing and "energy_charge" not in read.fields
    assert read.fields["current_charges"] == 427.39
    assert "did not add up" in read.notes[0]


def test_two_different_periods_or_kwh_are_left_blank() -> None:
    read = read_bill_text(BILL + "Last year: Sep 18, 2025 to Oct 19, 2025\nTotal 2,900 kWh\n")
    assert {"billing_period_start", "billing_period_end", "kwh_billed"} <= set(read.missing)


def test_year_comes_from_the_billing_date_across_new_year() -> None:
    read = read_bill_text("Billing Date: Jan 20, 2027\nDec 18 to Jan 19\n")
    assert (read.fields["billing_period_start"], read.fields["billing_period_end"]) == ("2026-12-18", "2027-01-19")


def test_unrelated_text_finds_nothing() -> None:
    read = read_bill_text("Dear customer, thank you.")
    assert read.fields == {} and "kwh_billed" in read.missing


def test_an_absent_line_is_unknown_not_zero() -> None:
    assert charges_gap_usd({"current_charges": 10.0, "energy_charge": 9.0}) is None


@pytest.mark.parametrize("line,key", [
    ("Current charges 427.39 Previous balance 554.99", "current_charges"),
    ("New charges $427.39 due by Nov 15, 2026 after which late fee of 5.00", "current_charges"),
    ("Total usage last month 3,772 kWh this month 3,106 kWh", "kwh_billed"),
    ("You used 100 kWh per day on average", "kwh_billed"),
    ("Energy Charge - Block 1 for 400 kWh 36.56", "kwh_billed"),
    ("Schedule 92 for Sep 18, 2026 to Sep 23, 2026", "billing_period_start"),
])
def test_an_unclear_line_is_left_blank(line: str, key: str) -> None:
    assert key not in read_bill_text(line).fields


@pytest.mark.parametrize("line,total", [
    ("Current Charges - 427.39", 427.39), ("Current Charges -$427.39", -427.39),
    ("Total New Charges $10.00 CR", -10.0), ("Total New Charges ($10.00)", -10.0),
])
def test_signs(line: str, total: float) -> None:
    assert read_bill_text(line).fields["current_charges"] == total


def test_a_long_run_of_spaces_is_quick() -> None:
    started = time.monotonic()
    read_bill_text("Service" + " " * 50_000 + "Total")
    assert time.monotonic() - started < 1.0
