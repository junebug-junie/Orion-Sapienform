"""cortex-exec strips debug recall blobs from a prompt only when the recall profile opted in."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXEC_ROOT = ROOT / "services" / "orion-cortex-exec"
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
if str(EXEC_ROOT) not in sys.path:
    sys.path.append(str(EXEC_ROOT))

from app.executor import _prompt_render_ctx  # noqa: E402


def test_prompt_render_ctx_strips_debug_recall_bundle_only_when_opted_in() -> None:
    ctx = {
        "memory_digest": "digest",
        "recall_fragments": [{"snippet": "fragment"}],
        "recall_memory_bundle_debug": {"items": [{"id": "1"}]},
        "memory_bundle": {"rendered": "digest", "items": [{"id": "1", "snippet": "raw"}]},
        "recall_prompt_safe_ctx": True,
    }
    slim = _prompt_render_ctx(ctx)
    assert "recall_fragments" not in slim
    assert "recall_memory_bundle_debug" not in slim
    assert slim["memory_bundle"] == {"rendered": "digest"}


def test_prompt_render_ctx_preserves_journal_lane_bundle_by_default() -> None:
    ctx = {
        "memory_digest": "digest",
        "recall_fragments": [{"snippet": "fragment"}],
        "memory_bundle": {"rendered": "digest", "items": [{"id": "1", "snippet": "raw"}]},
    }
    kept = _prompt_render_ctx(ctx)
    assert kept["recall_fragments"] == [{"snippet": "fragment"}]
    assert kept["memory_bundle"]["items"][0]["snippet"] == "raw"
