"""Hub and orion-durable-runs know a GPU pool refusal by the words this gateway writes (orion/hub/chat_turn_path.py
``refused_for_no_gpu``): then a chat message waits for a card. In other words it would spend its attempts and fail."""
from __future__ import annotations

import pytest

from orion.hub.chat_turn_path import refused_for_no_gpu

from app.passthrough_proxy import _recalled_body
from app.pool_placement import pool_unavailable_error


def test_a_refused_call_reads_as_no_gpu_in_the_words_the_harness_passes_on():
    refused = pool_unavailable_error(reason="shed:cabinet_hot", route="agent", work_class="agent")
    recalled = _recalled_body("recalled", "agent")["error"]
    for error in (refused, recalled):
        assert refused_for_no_gpu(f"API Error: 503 {error['message']}"), error
        assert refused_for_no_gpu(error["type"]), error


@pytest.mark.parametrize("reason", ["min_ctx_exceeds_class", "unknown_class"])
def test_a_refusal_that_waiting_can_not_change_is_not_one(reason):
    error = pool_unavailable_error(reason=reason, route="agent", work_class="agent")
    assert not refused_for_no_gpu(f"API Error: 503 {error['message']}")
