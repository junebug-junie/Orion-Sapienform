"""A trial the GPU pool stops continues where it stopped, and never mixes two prompts."""
import json

import pytest

from orion.living_memory.evals.run_memory_use_trial import PROMPT_VERSION, rows_so_far


def test_a_stopped_run_is_continued(tmp_path):
    assert rows_so_far(tmp_path) == []
    (tmp_path / "rows.json").write_text(json.dumps([{"correlation_id": "a"}]))
    (tmp_path / "report.json").write_text(json.dumps({"prompt_version": PROMPT_VERSION}))
    assert [r["correlation_id"] for r in rows_so_far(tmp_path)] == ["a"]


def test_readings_of_another_prompt_are_refused(tmp_path):
    (tmp_path / "rows.json").write_text("[]")
    (tmp_path / "report.json").write_text(json.dumps({"prompt_version": "older"}))
    with pytest.raises(SystemExit):
        rows_so_far(tmp_path)
