from __future__ import annotations

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "run_belief_self_echo_replay_eval", Path(__file__).with_name("run_belief_self_echo_replay_eval.py")
)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_belief_replay_has_no_unlabelled_chat_text_and_stays_within_allowance():
    out = _MOD.run()
    for name in ("injected", "recency"):
        p = out[name]
        assert p["rendered_chat_lines"] > 0, name
        assert p["unknown_chars"] == 0, name
        assert p["over_allowance"] == 0, name
        assert p["reply_halves_without_orion_label"] == 0, name
    assert out["injected"]["labels_reattached"] > 0
    # Peer replies (every fifth row) are labelled as the peer's and counted apart from Orion's.
    assert out["injected"]["peer_chars"] > 0
    # Whole rows: Orion's replies outweigh the prompts, so the cap must fire and shrink them.
    assert out["recency"]["bound_fired"] > 0
    assert out["recency"]["orion_after"] < out["recency"]["orion_before"]
    assert out["pass"]
