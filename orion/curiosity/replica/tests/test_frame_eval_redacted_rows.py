"""A redacted row of the frame eval's fixture is never called live, and the file says so itself."""
from __future__ import annotations

import json
import re

from orion.curiosity.replica.evals.run_replica_frame_eval import FIXTURE, pool_line, run


def test_a_redacted_row_is_never_counted_as_live():
    assert pool_line([{"prior_id": "a"}, {"prior_id": "b", "redacted": True}, {"prior_id": "c", "redacted": False}]) \
        == "2 live, 1 redacted"


def test_the_eval_output_says_how_many_rows_are_redacted():
    rows = json.loads(FIXTURE.read_text())["prior_rows"]
    redacted = [r for r in rows if r.get("redacted")]
    assert redacted
    (candidates,) = [detail for name, _, detail in run() if name == "candidates"]
    assert f"({len(rows) - len(redacted)} live, {len(redacted)} redacted, " in candidates


def test_a_row_with_a_bracket_is_marked():
    for r in json.loads(FIXTURE.read_text())["prior_rows"]:
        if re.search(r"\[[a-z][a-z ,]*\]", f"{r['claim']} {r.get('formed_from')}"):
            assert r.get("redacted") is True, r["prior_id"]
