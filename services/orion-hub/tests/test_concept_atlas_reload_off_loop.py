"""A graph reload behind the Concept Atlas must not hold the other Hub pages."""
import asyncio
import threading
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from scripts import concept_atlas_routes as routes


@pytest.mark.parametrize("path, method", [
    ("/api/substrate/concepts/summary", "snapshot"),
    ("/api/substrate/concepts/network", "query_concept_region"),
])
def test_other_pages_answer_while_the_graph_reloads(monkeypatch, path, method):
    release, entered, calls = threading.Event(), threading.Event(), []

    def slow(**_):
        calls.append(1)
        entered.set()
        release.wait(5)
        return SimpleNamespace(nodes={}, edges={}, slice=SimpleNamespace(nodes=[], edges=[]), truncated=False)

    monkeypatch.setattr(routes, "_get_substrate_store", lambda: SimpleNamespace(**{method: slow}))
    app = FastAPI()
    app.include_router(routes.router)

    @app.get("/other")
    async def other():
        return {"ok": True}

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub") as client:
            atlas = asyncio.create_task(client.get(path))
            while not entered.is_set():
                await asyncio.sleep(0.01)
            answered = (await client.get("/other")).status_code
            still_loading = not atlas.done()
            release.set()
            return answered, still_loading, (await atlas).status_code

    assert asyncio.run(run()) == (200, True, 200)
    assert len(calls) == 1  # one reload per request, never two


def test_a_failed_snapshot_is_not_an_empty_graph(monkeypatch):
    def broken():
        raise RuntimeError("no graph")

    monkeypatch.setattr(routes, "_get_substrate_store", lambda: SimpleNamespace(snapshot=broken))
    answer = routes.concept_atlas_summary(graph=None)
    assert (answer["available"], answer["reason"], answer["error"]) == (False, "snapshot_failed", "no graph")


def test_only_a_few_requests_wait_for_a_reload(monkeypatch):
    monkeypatch.setattr(routes, "_summary_slots", threading.BoundedSemaphore(1))
    answers = []

    def slow():
        answers.append(routes.concept_atlas_summary(graph=None))  # a second request during the reload
        return SimpleNamespace(nodes={}, edges={})

    monkeypatch.setattr(routes, "_get_substrate_store", lambda: SimpleNamespace(snapshot=slow))
    assert routes.concept_atlas_summary(graph=None)["available"] is True
    assert answers[0]["reason"] == "graph_reloading"
    assert routes.concept_atlas_summary(graph=None)["available"] is True  # the slot came back


def _analytics(read):
    return SimpleNamespace(summary=read, resolve_node=lambda _: read())


@pytest.mark.parametrize("path", ["structure", "neighborhood?node=a", "path?from=a&to=b"])
def test_only_a_few_graph_reads_hold_a_thread(monkeypatch, path):
    """The fifth is told so at once; the slots come back when the reads end, also when they fail."""
    release, running = threading.Event(), []

    def read():
        running.append(1)
        release.wait(5)
        raise RuntimeError("graph gone")

    monkeypatch.setattr(routes, "_graph_read_slots", threading.BoundedSemaphore(4))
    monkeypatch.setattr(routes, "_build_graph_analytics", lambda graph: (_analytics(read), "substrate"))
    app = FastAPI()
    app.include_router(routes.router)
    url = f"/api/substrate/concepts/{path}"

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub") as client:
            held = [asyncio.create_task(client.get(url)) for _ in range(4)]
            while len(running) < 4:
                await asyncio.sleep(0.01)
            fifth = (await client.get(url)).json()["reason"]
            release.set()
            first = {(await h).json()["reason"] for h in held}
            return fifth, first, (await client.get(url)).json()["reason"]

    assert asyncio.run(run()) == ("graph_busy", {"graph_analytics_error"}, "graph_analytics_error")
