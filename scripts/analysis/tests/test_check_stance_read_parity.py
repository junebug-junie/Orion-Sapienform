"""The before and after check of a stance's graph read counts a turn sent to the second source as different (PR #6061, review 2)."""

from __future__ import annotations

import pytest

from orion.graph import falkor_client
from orion.substrate import falkor_anchor_store
from scripts.analysis import check_stance_read_parity as parity

SAME = {"stance orion": ["a"], "mind orion": [("a", 1, 0.5, 0.5)]}
OTHER = {"stance orion": ["b"], "mind orion": [("b", 1, 0.5, 0.5)]}
NONE = {"stance orion": [], parity.FALLBACK: ["no concept from the graph"]}


@pytest.mark.parametrize("before, full, after, said", [
    (SAME, SAME, SAME, "same"), (SAME, OTHER, SAME, "differs"), (SAME, SAME, OTHER, "moved"),
    (NONE, SAME, NONE, "fallback"), (SAME, SAME, NONE, "fallback"),
    (NONE, NONE, NONE, "fallback")])    # both reads blank is no agreement: the stance used its second source
def test_the_second_source_is_never_the_same(before, full, after, said) -> None:
    assert parity.verdict(before, full, after) == said


@pytest.mark.parametrize("broken", ["blank", "raises"])
def test_a_run_with_a_blank_or_failed_read_ends_in_different(broken, monkeypatch, capsys) -> None:
    monkeypatch.setenv("FALKORDB_URI", "redis://unused")
    monkeypatch.setattr(falkor_client, "RedisGraphQueryClient", lambda **_k: object())

    class _Small:
        def __init__(self, **_k) -> None: ...

    def shown(store):
        if not isinstance(store, _Small):
            return SAME
        if broken == "raises":
            raise RuntimeError("short_read")
        return NONE

    monkeypatch.setattr(parity, "full_store", lambda *_a, **_k: object())
    monkeypatch.setattr(falkor_anchor_store, "FalkorAnchorStanceStore", _Small)
    monkeypatch.setattr(parity, "shown", shown)
    assert parity.main() == 1
    said = capsys.readouterr().out
    assert "rounds the same: 0  different: 5 (second source: 5)" in said and "second source:" in said


def test_a_belief_set_with_no_concept_is_the_second_source() -> None:
    class _Empty:
        def snapshot(self):
            return falkor_anchor_store.MaterializedSubstrateGraphState(nodes={}, edges={}, node_identity_index={}, edge_identity_index={})

        def query_concept_region(self, **_k):
            from orion.substrate.store import InMemorySubstrateGraphStore

            return InMemorySubstrateGraphStore().query_concept_region(**_k)

    assert parity.FALLBACK in parity.shown(_Empty())
