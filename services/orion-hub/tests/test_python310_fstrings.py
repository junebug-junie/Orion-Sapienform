"""Hub's image runs Python 3.10; CI runs 3.12, which accepts f-strings that 3.10 cannot read.

On 2026-12-24 one such line in prime_gate_routes.py passed CI and stopped Hub from starting.
"""
import io
import sys
import tokenize
from pathlib import Path

import pytest

HUB = Path(__file__).resolve().parents[1]
ROOT = HUB.parents[1]


def reused_quotes(source: str) -> list[int]:
    """Lines where a string inside an f-string uses the quote that the f-string itself is written in."""
    if sys.version_info < (3, 12):
        compile(source, "<source>", "exec")
        return []
    bad, open_quotes = [], []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type in (tokenize.FSTRING_START, tokenize.STRING):
            quote = tok.string.lstrip("rRbBuUfF")
            quote = quote[:3] if quote[:3] in ('"""', "'''") else quote[:1]
            if any(quote.startswith(q) for q in open_quotes):
                bad.append(tok.start[0])
            if tok.type == tokenize.FSTRING_START:
                open_quotes.append(quote)
        elif tok.type == tokenize.FSTRING_END:
            open_quotes.pop()
    return bad


@pytest.mark.skipif(sys.version_info < (3, 12), reason="3.10 refuses the line by itself")
def test_the_line_that_stopped_hub_is_caught():
    assert reused_quotes('x = f\'{escape(f"/gate/{rec["gate_id"]}/stop")}\'\n') == [1]
    assert reused_quotes("x = f'{escape(url)}' + f\"{rec['gate_id']}\"\n") == []


def test_hub_and_the_shared_code_can_be_read_by_python_310():
    files = [*(HUB / "scripts").rglob("*.py"), *(HUB / "app").rglob("*.py"), *(ROOT / "orion").rglob("*.py")]
    assert len(files) > 100
    bad = {str(p.relative_to(ROOT)): lines for p in files if (lines := reused_quotes(p.read_text(encoding="utf-8")))}
    assert not bad
