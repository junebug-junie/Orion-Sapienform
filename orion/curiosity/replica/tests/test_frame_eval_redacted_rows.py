"""A redacted row of the frame eval's fixture is never called live, and the file says so itself."""
from __future__ import annotations

import hashlib
import json
import re

from orion.curiosity.replica.evals.run_replica_frame_eval import FIXTURE, pool_line, run


def test_a_redacted_row_is_never_counted_as_live():
    assert pool_line([{"prior_id": "a"}, {"prior_id": "b", "redacted": True}, {"prior_id": "c", "redacted": False}]) \
        == "2 as captured, 1 redacted"


def test_the_eval_output_says_how_many_rows_are_redacted():
    rows = json.loads(FIXTURE.read_text())["prior_rows"]
    redacted = [r for r in rows if r.get("redacted")]
    assert redacted
    (candidates,) = [detail for name, _, detail in run() if name == "candidates"]
    assert f"({len(rows) - len(redacted)} as captured, {len(redacted)} redacted, " in candidates


# This row's text is as captured; only its prior id is a placeholder.
PLACEHOLDER_ID_ONLY = {"self:her_state_recorded_in_her_words_only_20261026"}


def test_a_row_is_marked_exactly_when_it_uses_brackets_or_a_placeholder_id():
    rows = json.loads(FIXTURE.read_text())["prior_rows"]
    bracketed = {r["prior_id"] for r in rows
                 if re.search(r"\[[a-z][a-z ,]*\]", f"{r['prior_id']} {r['claim']} {r.get('formed_from')}")}
    assert {r["prior_id"] for r in rows if r.get("redacted")} == bracketed | PLACEHOLDER_ID_ONLY


def test_every_unmarked_row_is_the_captured_one():
    """A row changed without the mark, by brackets or by plain words, changes this hash (taken from the retired file)."""
    data = json.loads(FIXTURE.read_text())
    unmarked = [r for r in data["prior_rows"] if not r.get("redacted")]
    digest = hashlib.sha256(json.dumps(unmarked, sort_keys=True).encode()).hexdigest()
    assert digest == data["replaces"]["unmarked_rows_sha256"]
