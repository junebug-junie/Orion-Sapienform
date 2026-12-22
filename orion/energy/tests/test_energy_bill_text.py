"""Bill text -> form fields. NOVEMBER and OCTOBER are the charge and meter lines of two real bills as
pdfium extracts them (names, address, account and meter numbers removed). BILL is a made-up layout that
keeps the other date and kWh wordings covered."""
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


NOVEMBER = """BILLING DATE: Nov 19, 2026
DUE DATE: Dec 15, 2026
AMOUNT DUE: $338.78
A late payment charge of 1% may be
Date Due: Dec 15, 2026
AMOUNT DUE: $338.78
Previous Account Balance 427.39
Payments/Credits -427.39
New Charges +338.78
Total Payments $427.39
Note: You're helping the environment and yourself by participating in paperless billing - here's a $0.50 credit.
000000000 Oct 19, 2026 Nov 18, 2026 30 19405 21978 1.0 2,573 kwh
NEW CHARGES - 11/26 UNITS COST PER UNIT CHARGE
Basic Charge - Single Phase 12.00
Energy Charge Winter Block 1 400 kwh 0.0870200 34.81
Energy Charge Winter Block 2 2,173 kwh 0.1108520 240.88
Renewable Energy Adjustment -0.0053000 -1.46
Energy Balancing Account 0.0763000 21.04
Schedule 92 Deferral 0.0178000 5.12
Customer Efficiency Services 0.0384000 11.34
Elec Vehicle Infrastructure 0.0017000 0.50
Home Electric Lifeline Program 0.16
Paperless Bill Credit -0.50
Utah Sales Tax 0.0460000 14.89
Total New Charges 338.78
Total kwh 2573 0
Avg. kwh per Day 86 0
"""
OCTOBER = """BILLING DATE: Oct 20, 2026
DUE DATE: Nov 15, 2026
AMOUNT DUE: $427.39
New Charges +427.39
000000000 Sep 18, 2026 Oct 19, 2026 31 16299 19405 1.0 3,106 kwh
Basic Charge - Single Phase 12.00
Energy Charge Summer Block 1 for 12 day(s) 155 kwh 0.0983320 15.24
Energy Charge Summer Block 2 for 12 day(s) 1,047 kwh 0.1252630 131.15
Energy Charge Winter Block 1 for 19 day(s) 245 kwh 0.0870200 21.32
Energy Charge Winter Block 2 for 19 day(s) 1,659 kwh 0.1108520 183.90
Renewable Energy Adjustment -0.0053000 -1.86
Energy Balancing Account 0.0763000 26.83
Schedule 92 Deferral
 for 25 day(s) 0.0178000 5.22
 for 6 day(s) 0.0117000 0.82
Customer Efficiency Services 0.0384000 14.46
Elec Vehicle Infrastructure 0.0017000 0.64
Home Electric Lifeline Program 0.16
Paperless Bill Credit -0.50
NEW CHARGES - 10/26 - CONTINUED UNITS COST PER UNIT CHARGE
Utah Sales Tax 0.0440000 18.01
Total New Charges 427.39
"""


@pytest.mark.parametrize("text,expected", [
    (NOVEMBER, {"billing_period_start": "2026-10-19", "billing_period_end": "2026-11-18", "due_date": "2026-12-15",
                "kwh_billed": 2573.0, "current_charges": 338.78, "amount_due": 338.78, "energy_charge": 275.69,
                "customer_charge": 12.0, "adjustments": 36.54, "fees": 0.16, "taxes": 14.89, "credits": -0.5}),
    # The same numbers typed off this bill by hand on 2026-10-22.
    (OCTOBER, {"billing_period_start": "2026-09-18", "billing_period_end": "2026-10-19", "due_date": "2026-11-15",
               "kwh_billed": 3106.0, "current_charges": 427.39, "amount_due": 427.39, "energy_charge": 351.61,
               "customer_charge": 12.0, "adjustments": 46.11, "fees": 0.16, "taxes": 18.01, "credits": -0.5}),
])
def test_reads_the_real_bills_whole(text: str, expected: dict) -> None:
    read = read_bill_text(text)
    assert read.fields == expected
    assert read.missing == () and read.notes == ()


def test_two_meter_rows_leave_period_and_kwh_blank() -> None:
    row = "000000001 Oct 19, 2026 Nov 18, 2026 30 0 100 1.0 100 kwh\n"
    assert {"billing_period_start", "kwh_billed"} <= set(read_bill_text(NOVEMBER + row).missing)


def test_a_late_fee_is_a_fee() -> None:
    read = read_bill_text(NOVEMBER.replace("Total New Charges 338.78", "Late Payment Charge 0.0100000 3.98\nTotal New Charges 342.76")
                          .replace("New Charges +338.78", "New Charges +342.76"))
    assert read.fields["fees"] == 4.14 and read.missing == ()


def test_a_rider_no_pattern_names_is_never_filed_under_another() -> None:
    new = "Wildfire Fund Surcharge\n for 30 day(s) 0.0100000 2.76\nTotal New Charges 341.54"
    read = read_bill_text(NOVEMBER.replace("Total New Charges 338.78", new).replace("New Charges +338.78", "New Charges +341.54"))
    assert "adjustments" not in read.fields and "taxes" in read.missing
    assert "did not add up" in read.notes[0]
