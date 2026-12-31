"""Bonsai 2.5's embedded GGUF template, patched with our two hunks, must equal the shipped template.

Pins the 2026-11-30 swap: if prism-ml changes the template, this fails once the fixture is refreshed
(fixture = chat_template from the HF repo prism-ml/Ternary-Bonsai-2.5-27B-GGUF).
"""
from pathlib import Path

from bonsai_template_patch import EDITS

HERE = Path(__file__).parent
ROOT = HERE.parents[2]


def test_patched_25_template_equals_shipped_template():
    t = (HERE / "fixtures" / "bonsai_2_5_embedded_template.jinja").read_text()
    for old, new in EDITS:
        assert t.count(old) == 1
        t = t.replace(old, new)
    shipped = (ROOT / "config/chat_templates/ternary-bonsai-2-27b.jinja").read_text().split("{#- Orion:")[0]
    assert shipped.rstrip() == t.rstrip()
