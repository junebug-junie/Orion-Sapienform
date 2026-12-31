from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import pytest

import stale_channel_node_cleanup as cleanup  # type: ignore
from stale_channel_node_cleanup import _fetch_channel_rows, compute_stale_channel_candidates  # type: ignore


def test_literal_uuid_reply_channel_is_a_candidate() -> None:
    catalog_names = {"orion:vision:reply:*"}
    rows = [
        {"channel": "orion:vision:reply:7486bd55-b055-44ce-981e-ae5b95d8032d", "edge_count": 1},
    ]

    candidates = compute_stale_channel_candidates(rows, catalog_names)

    assert len(candidates) == 1
    assert candidates[0]["normalizes_to"] == "orion:vision:reply:*"


def test_real_catalog_entry_is_never_a_candidate() -> None:
    catalog_names = {"orion:system:health"}
    rows = [{"channel": "orion:system:health", "edge_count": 500000}]

    candidates = compute_stale_channel_candidates(rows, catalog_names)

    assert candidates == []


def test_wildcard_node_itself_is_never_a_candidate() -> None:
    # The wildcard target node's own name normalizes to itself -- it must
    # never be selected for deletion, only the literal nodes that collapse
    # *into* it.
    catalog_names = {"orion:vision:reply:*"}
    rows = [{"channel": "orion:vision:reply:*", "edge_count": 1501}]

    candidates = compute_stale_channel_candidates(rows, catalog_names)

    assert candidates == []


def test_unmatched_literal_channel_with_no_wildcard_is_not_a_candidate() -> None:
    # A channel with no catalog wildcard pattern at all -- normalize_channel_name
    # returns it unchanged, so it must not be treated as stale debt.
    catalog_names = {"orion:system:health"}
    rows = [{"channel": "orion:some:undeclared:channel", "edge_count": 1}]

    candidates = compute_stale_channel_candidates(rows, catalog_names)

    assert candidates == []


def test_mixed_batch_only_flags_the_stale_ones() -> None:
    catalog_names = {"orion:system:health", "orion:vision:reply:*"}
    rows = [
        {"channel": "orion:system:health", "edge_count": 500000},
        {"channel": "orion:vision:reply:*", "edge_count": 1501},
        {"channel": "orion:vision:reply:aaaa-bbbb", "edge_count": 1},
        {"channel": "orion:vision:reply:cccc-dddd", "edge_count": 1},
    ]

    candidates = compute_stale_channel_candidates(rows, catalog_names)

    assert {c["channel"] for c in candidates} == {
        "orion:vision:reply:aaaa-bbbb",
        "orion:vision:reply:cccc-dddd",
    }


def test_fetch_pages_past_the_falkordb_resultset_cap() -> None:
    # FalkorDB silently truncates any single result at RESULTSET_SIZE (10000
    # by default). Live 2026-10-02 an unpaged fetch saw 10,000 of 118,112
    # Channel nodes, so the cleanup reported <9% of the real debt.
    names = [f"orion:gpu_pool:reply:{i:05d}" for i in range(12)]

    class PagingClient:
        def graph_query(self, cypher: str, params: dict | None = None) -> list[dict]:
            assert "id(ch) > $after" in cypher
            page = [i for i in range(len(names)) if i > params["after"]][: params["limit"]]
            return [{"nid": i, "channel": names[i], "edge_count": 1} for i in page]

    rows = _fetch_channel_rows(PagingClient(), page_size=5)

    assert [r["channel"] for r in rows] == names


class _GraphClient:
    """Three stale reply channels; ``damaged`` maps a channel to its empty edge's id."""

    NAMES = [f"orion:vision:reply:{n}" for n in ("aaaa", "bbbb", "cccc")]

    def __init__(self, damaged: dict[str, int]) -> None:
        self.damaged = damaged
        self.deleted: list[str] = []

    def graph_query(self, cypher: str, params: dict | None = None) -> list[dict]:
        if "DELETE" in cypher:
            self.deleted += params["names"]
            return []
        if "keys(e)" in cypher:
            # Any edge type, both directions: what DETACH DELETE removes.
            assert "(ch:Channel {channel: name})-[e]-()" in cypher
            assert "size(keys(e)) = 0" in cypher
            return [{"edge_id": self.damaged[n], "channel": n} for n in params["names"] if n in self.damaged]
        return [{"nid": i, "channel": n, "edge_count": 1} for i, n in enumerate(self.NAMES)]


def _run_execute(monkeypatch: pytest.MonkeyPatch, client: _GraphClient) -> None:
    monkeypatch.setattr(cleanup, "RedisGraphQueryClient", lambda **_: client)
    monkeypatch.setattr(cleanup, "load_channel_catalog_names", lambda: {"orion:vision:reply:*"})
    monkeypatch.setattr(sys, "argv", ["cleanup", "--execute", "--batch-size", "2"])
    cleanup.main()


def test_execute_refuses_while_an_edge_is_damaged(monkeypatch: pytest.MonkeyPatch) -> None:
    # Live 2026-12-24: deleting an edge with no properties segfaulted FalkorDB.
    # The damaged one sits in the second batch; the first must not be deleted either.
    client = _GraphClient({"orion:vision:reply:cccc": 118016})

    with pytest.raises(SystemExit, match="REFUSED"):
        _run_execute(monkeypatch, client)

    assert client.deleted == []


def test_execute_deletes_when_no_edge_is_damaged(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _GraphClient({})

    _run_execute(monkeypatch, client)

    assert client.deleted == client.NAMES


def test_a_failed_damage_scan_deletes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    class _ScanTimesOut(_GraphClient):
        def graph_query(self, cypher: str, params: dict | None = None) -> list[dict]:
            if "keys(e)" in cypher:
                raise RuntimeError("Query timed out")
            return super().graph_query(cypher, params)

    client = _ScanTimesOut({})

    with pytest.raises(RuntimeError, match="timed out"):
        _run_execute(monkeypatch, client)

    assert client.deleted == []
