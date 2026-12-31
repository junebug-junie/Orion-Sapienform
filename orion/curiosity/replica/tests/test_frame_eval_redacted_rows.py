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


# Digests of the retired capture (git blob d12dba2493), kept here so that the fixture does not vouch for itself.
# CI does not re-derive them: a clone there can be shallow. By hand, in a full clone:
#   captured_digests(json.loads(<git cat-file blob d12dba2493>), marked=<positions of the fixture's marked rows>)
CAPTURED = {
    "captured_at": "cbb79abb2e1a94ca94e0eb2d8b9a28bf6d92d8f989d61fbceffc0959e70cb443",
    "history_per_prior": "d38952e81b9aa7388627c74ea47438b1b11a790bcd7d9c123dcf2966b52f0ba4",
    "runs": "37c44940a9b929663ad87e48ba1b88c0fe86d70b5c88cff151a58803bc0392d4",
    "outcomes": "75fc3492a887ae6d85d1a7e3e7de5ce6f4eeb0640931f2e22524f6716fed7903",
    "digest_meta": "23340d80233873aa98f25158fc66b39b7518815926538417ace35c17ea7a55a9",
    "prime_concerns_view": "a7b0386f80f900eda9c84c93d53dd66b5ff516530280a7de55f2e2ae3c6ad127",
    "regulate_hash": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
    "pending_focus": "73797c869883523312480805429ad1110c747784c1cdd63417cb2ddf61a8e2fe",
    "unmarked_rows": "248fff8a1125ec83c78b045a9ba1cceab9436436b3ce78ed8cbc27fd1833a22b",
    "marked_rows_without_text": "9c7dd47bb9e8a67e4b3ed5c11a70e9df76ad67ca02a6dba42af228a64a108009",
}
# This one is of the new file: the bracketed wording itself, which is not as captured.
MARKED_TEXT = "3e9e7ea2b369dd83c61549685cf1b018edd3640894b458b7406e19a3748a7742"
TEXT_FIELDS = {"prior_id", "claim", "formed_from", "redacted"}  # the only fields in which a marked row may differ


def captured_digests(data: dict, marked: set[int]) -> dict[str, str]:
    """One digest per part of the data. `source` and `replaces` describe the file and are not compared. Of a marked row: its position and every field that is not text."""
    rows = data["prior_rows"]
    parts = {k: v for k, v in data.items() if k not in ("source", "replaces", "prior_rows")}
    parts["unmarked_rows"] = [r for i, r in enumerate(rows) if i not in marked]
    parts["marked_rows_without_text"] = [[i, {k: v for k, v in rows[i].items() if k not in TEXT_FIELDS}] for i in sorted(marked)]
    return {k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest() for k, v in parts.items()}


def test_the_text_of_the_marked_rows_does_not_change_unnoticed():
    marked = [r for r in json.loads(FIXTURE.read_text())["prior_rows"] if r.get("redacted")]
    text = [{k: r.get(k) for k in sorted(TEXT_FIELDS)} for r in marked]
    assert hashlib.sha256(json.dumps(text, sort_keys=True).encode()).hexdigest() == MARKED_TEXT


def test_everything_but_the_text_of_the_marked_rows_is_as_captured():
    """A change in any section, by brackets or by plain words, or a new section, fails and is named."""
    data = json.loads(FIXTURE.read_text())
    marked = {i for i, r in enumerate(data["prior_rows"]) if r.get("redacted")}
    assert captured_digests(data, marked) == CAPTURED


def test_the_eval_output_says_how_many_candidates_are_redacted_rows():
    (candidates,) = [detail for name, _, detail in run() if name == "candidates"]
    assert "4 of the 60 candidates are redacted rows" in candidates
