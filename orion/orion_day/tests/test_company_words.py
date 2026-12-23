"""Two cameras can see one sit-down (issue #5770): every company line says which camera's place it is."""

from types import SimpleNamespace

import pytest

from orion.orion_day.temporal_core import company_words


@pytest.mark.parametrize("ref, label, want", [
    ("cam0", "juniper", "juniper in the office"),
    ("carbon", "juniper", "juniper in front of the laptop"),
    ("carbon", "", "someone in front of the laptop"),
    ("cam0", "Juniper (probably) in the office: typing", "Juniper (probably) in the office: typing"),
    ("porch", "", "porch"),
])
def test_a_company_line_always_names_the_place(ref, label, want):
    assert company_words(SimpleNamespace(subject_ref=ref, subject_label=label)) == want
