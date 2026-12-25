"""#3455: FalkorDB's cached plan for the exact native-node scan text returned
each row's node_id in the decay_floor column, so every reload failed. The
store re-reads a fully-undecodable page once with a fixed plan-cache-bypass
variant of the query text, and reports the in-memory vs durable node gap."""
from __future__ import annotations

import logging

from orion.substrate.evals.complete_hydration_fixture import CappedClient, build
from orion.substrate.falkor_store import FalkorSubstrateStore

SUFFIX = FalkorSubstrateStore._PLAN_CACHE_BYPASS_SUFFIX


def _is_node_scan(cypher: str) -> bool:
    return "RETURN n.node_id AS node_id" in cypher


class StalePlanClient(CappedClient):
    """The exact node-scan text returns node_id in decay_floor (the live #3455
    shape); the bypass variant returns the stored rows. ``variant_bad`` makes
    the variant shifted too."""

    def __init__(self, *, variant_bad: bool = False, **kw):
        super().__init__(**kw)
        self.variant_bad = variant_bad

    def graph_query(self, cypher, params=None):
        rows = super().graph_query(cypher, params)
        if not _is_node_scan(cypher):
            return rows
        if cypher.endswith(SUFFIX) and not self.variant_bad:
            return rows
        return [dict(row, decay_floor=row["node_id"]) for row in rows]


def _node_scan_texts(client):
    return [q for q, _ in client.calls if _is_node_scan(q)]


def test_shifted_cached_plan_is_retried_with_variant_and_reload_succeeds(caplog):
    client = StalePlanClient()
    with caplog.at_level(logging.WARNING, logger="orion.substrate.falkor_store"):
        store = build(client)
    assert store.last_hydrate_ok is True
    assert store.last_scan_receipt.complete and store.last_hydrate_node_count == 7
    assert store.hydrate_plan_cache_retries_total == 1
    assert store.hydrate_plan_cache_recovered_total == 1
    assert store.last_scan_receipt.plan_cache_retries == 1
    texts = _node_scan_texts(client)
    # One bad exact read, then the variant for the rest of the scan.
    assert not texts[0].endswith(SUFFIX) and all(t.endswith(SUFFIX) for t in texts[1:])
    # Fixed variant set: exactly two distinct texts ever sent for this scan.
    assert len(set(texts)) == 2
    suspect = [r.getMessage() for r in caplog.records if "falkor_hydrate_plan_cache_suspect" in r.getMessage()]
    assert len(suspect) == 1 and "decay_floor" in suspect[0] and "node0" in suspect[0]


def test_one_truly_bad_row_does_not_hide_that_the_other_text_works():
    """A poisoned text and a bad row on the same page: the working text must still
    be remembered, or every reload pays for the poisoned one again."""
    client = StalePlanClient()
    client._hydrate_node_rows[0]["anchor_scope"] = "invalid"
    store = build(client)
    store._hydrate_from_durable()
    assert store.last_hydrate_ok is True and store.last_scan_receipt.node_count == 6
    assert store.hydrate_plan_cache_retries_total == 1
    assert store.hydrate_plan_cache_recovered_total == 1


def test_variant_also_bad_fails_as_before_and_keeps_old_cache():
    client = StalePlanClient()
    store = build(client)
    good_cache = store._cache
    client.variant_bad = True
    store._hydrate_from_durable()
    assert store.last_hydrate_ok is False
    assert store._cache is good_cache
    assert not store.last_scan_receipt.complete
    # Names the row and the error type, never the value (issue #5919).
    assert "node_id='node0' reason=ValueError" in store.last_scan_receipt.reason
    assert store.hydrate_plan_cache_retries_total == 2
    assert store.hydrate_plan_cache_recovered_total == 1


def test_partly_bad_page_is_not_retried():
    client = CappedClient(cap=1000)
    client._hydrate_node_rows[3]["decay_floor"] = "node3"
    store = build(client)
    # One bad row is skipped and counted (issue #5919); it is not a poisoned plan.
    assert store.last_hydrate_ok is True
    assert store.hydrate_integrity_anomalies == {"refused_node": 1}
    assert store.hydrate_plan_cache_retries_total == 0
    assert all(not q.endswith(SUFFIX) for q, _ in client.calls)


def _bad_middle_page(cypher, params, rows):
    """Page two of three, all rows shifted. Pages of 2 stand for a low server cap."""
    if _is_node_scan(cypher) and params["after_id"] == 1:
        return [dict(row, decay_floor=row["node_id"]) for row in rows]
    return rows


def test_a_short_bad_page_in_the_middle_is_still_retried_with_the_other_text():
    class Client(CappedClient):
        def graph_query(self, cypher, params=None):
            rows = super().graph_query(cypher, params)
            return rows if cypher.endswith(SUFFIX) else _bad_middle_page(cypher, params, rows)

    store = build(Client())
    assert store.last_hydrate_ok and store.last_scan_receipt.node_count == 7
    assert store.hydrate_integrity_anomalies == {}
    assert store.hydrate_plan_cache_recovered_total == 1


def test_a_short_middle_page_bad_in_both_texts_is_counted_against_the_budget():
    class Client(CappedClient):
        def graph_query(self, cypher, params=None):
            return _bad_middle_page(cypher, params, super().graph_query(cypher, params))

    store = build(Client(edges=0))
    assert store.last_hydrate_ok and store.last_scan_receipt.node_count == 5
    assert store.hydrate_integrity_anomalies == {"refused_node": 2}


def test_short_pages_bad_in_both_texts_all_through_the_scan_are_a_failed_load():
    """No page is long enough to be called broken by itself. The budget stops it."""
    class Client(CappedClient):
        def graph_query(self, cypher, params=None):
            rows = super().graph_query(cypher, params)
            if self.poisoned and _is_node_scan(cypher) and params["after_id"] > -1:
                return [dict(row, decay_floor=row["node_id"]) for row in rows]
            return rows

    client = Client(nodes=200, edges=0, cap=10)
    client.poisoned = False
    store = build(client)
    cache, client.poisoned = store._cache, True
    store._hydrate_from_durable()
    assert not store.last_hydrate_ok and store._cache is cache
    assert "190 of 200 nodes refused" in store.last_scan_receipt.reason


def test_clean_scan_never_sends_variant():
    client = CappedClient()
    store = build(client)
    assert store.last_hydrate_ok is True and store.hydrate_plan_cache_retries_total == 0
    assert all(not q.endswith(SUFFIX) for q, _ in client.calls)


def test_node_gap_reads_zero_on_full_reload():
    store = build(CappedClient())
    assert store.last_durable_node_count == 7
    assert store.last_node_count_gap == 0
    receipt = store.last_scan_receipt
    assert (receipt.durable_node_count, receipt.node_count_gap) == (7, 0)


def test_node_gap_alarms_when_failed_reload_leaves_partial_cache(caplog):
    client = CappedClient(nodes=0, edges=0)
    store = build(client)
    assert store.last_node_count_gap == 0
    # The durable graph grows to 200 nodes but every reload now fails, so the
    # in-memory graph stays empty: the #3455 starved-reader state.
    client._hydrate_node_rows = [dict(r) for r in CappedClient(nodes=200, edges=0)._hydrate_node_rows]
    for row in client._hydrate_node_rows:
        row["decay_floor"] = row["node_id"]
    with caplog.at_level(logging.WARNING, logger="orion.substrate.falkor_store"):
        store._hydrate_from_durable()
    assert store.last_hydrate_ok is False
    assert store.last_node_count_gap == 200
    assert store.last_scan_receipt.node_count_gap == 200
    assert any("falkor_substrate_hydrate_node_gap" in r.getMessage() and "gap=200" in r.getMessage()
               for r in caplog.records)


def test_node_count_error_leaves_gap_unknown_and_reload_ok():
    class NoCount(CappedClient):
        def graph_query(self, cypher, params=None):
            if "AS node_count" in cypher:
                raise ConnectionError("count down")
            return super().graph_query(cypher, params)

    store = build(NoCount())
    assert store.last_hydrate_ok is True
    assert store.last_node_count_gap is None and store.last_scan_receipt.node_count_gap is None


def test_bypass_is_remembered_so_later_reloads_skip_the_poisoned_text(caplog):
    client = StalePlanClient()
    store = build(client)
    client.calls.clear()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="orion.substrate.falkor_store"):
        store._hydrate_from_durable()
    assert store.last_hydrate_ok is True
    assert all(t.endswith(SUFFIX) for t in _node_scan_texts(client))
    assert store.hydrate_plan_cache_retries_total == 1
    assert not any("falkor_hydrate_plan_cache_suspect" in r.getMessage() for r in caplog.records)


def test_flips_back_to_exact_text_when_variant_goes_bad_and_exact_heals():
    class VariantPoisoned(CappedClient):
        def graph_query(self, cypher, params=None):
            rows = super().graph_query(cypher, params)
            if _is_node_scan(cypher) and cypher.endswith(SUFFIX) == self.poison_variant:
                return [dict(row, decay_floor=row["node_id"]) for row in rows]
            return rows

    client = VariantPoisoned()
    client.poison_variant = False  # exact text poisoned first
    store = build(client)
    assert store.last_hydrate_ok and store._plan_cache_bypass
    client.poison_variant = True  # now the variant goes bad, exact heals
    store._hydrate_from_durable()
    assert store.last_hydrate_ok is True and not store._plan_cache_bypass
    assert store.hydrate_plan_cache_recovered_total == 2


def test_none_returning_decode_page_is_retried(monkeypatch):
    from orion.substrate import falkor_store as fs

    real = fs.decode_node
    client = StalePlanClient()
    client.calls.clear()
    monkeypatch.setattr(fs, "decode_node", lambda row: None if row["decay_floor"] == row["node_id"] else real(row))
    store = build(client)
    assert store.last_hydrate_ok is True and store.hydrate_plan_cache_recovered_total == 1


def test_unknown_kind_nodes_do_not_count_as_gap():
    client = CappedClient(nodes=120, edges=0)
    for row in client._hydrate_node_rows[:100]:
        row["node_kind"] = "kind_from_the_future"
    store = build(client)
    assert store.last_hydrate_ok is True and store.hydrate_skipped_unknown_nodes == 100
    assert store.last_durable_node_count == 120 and store.last_node_count_gap == 0
