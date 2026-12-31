"""Prime's findings on the Hub (scripts/prime_agenda_routes.py, issue #5158): what Juniper sees, and where her answers go."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient

from orion.prime import agenda as ag
from orion.prime.tests.agenda_world import DOCK, T0, WORDS, busy, upstream
from scripts import prime_agenda_routes as mod

HUB = Path(__file__).resolve().parents[1]
FIXTURE = HUB / "tests" / "fixtures" / "prime_agenda_state.json"
PAGE = {"X-Requested-With": "orion-hub"}
LOST = {"read": httpx.ReadTimeout, "connect": httpx.ConnectError}


class Mind:
    def __init__(self):
        self.reply, self.asked = (200, upstream(busy())), []

    def __call__(self, request):
        self.asked.append((request.method, request.url.raw_path.decode(), json.loads(request.content or b"null")))
        if isinstance(self.reply, str):
            raise LOST[self.reply]("lost", request=request)
        code, body = self.reply
        return httpx.Response(code, json=body) if not isinstance(body, str) else httpx.Response(code, text=body)


def caller(app, host):
    async def from_host(scope, receive, send):
        await app({**scope, "client": (host, 5)}, receive, send)
    return TestClient(from_host)


@pytest.fixture
def hub(monkeypatch):
    mind = Mind()
    monkeypatch.setattr(mod, "_http", lambda timeout: httpx.AsyncClient(base_url="http://mind", transport=httpx.MockTransport(mind)))
    monkeypatch.setattr(mod, "_read_words", lambda refs: {r: WORDS[r] for r in refs if r in WORDS})
    app = FastAPI()
    app.include_router(mod.router)
    client = caller(app, "100.64.0.9")
    client.hub = app
    return client, mind


def test_the_page_gets_the_agenda_in_words_and_the_page_test_reads_the_same_reply(hub):
    """The fixture is what static/js/prime-agenda.test.js renders, so a key that changes here fails there too."""
    client, _ = hub
    got = client.get("/api/prime-agenda/state").json()
    same = [json.dumps(x, sort_keys=True).replace("+00:00", "Z") for x in (got, json.loads(FIXTURE.read_text(encoding="utf-8")))]
    assert same[0] == same[1], "the reply changed: write it to the fixture, and run node --test on the page"
    assert (got["wakes_used"], got["wakes_budget"], got["words_error"]) == (3, 8, None)
    assert "“the dock”" in got["threads"][0]["findings"][0]["label"]


def test_an_empty_agenda_is_on_and_has_nothing(hub):
    client, mind = hub
    mind.reply = (200, upstream(ag.new_agenda(T0)))
    got = client.get("/api/prime-agenda/state").json()
    assert got["on"] is True and got["threads"] == got["looks"] == got["over"] == []


def test_switched_off_is_not_empty_and_not_an_error(hub):
    client, mind = hub
    mind.reply = (404, {"detail": "the agenda is off (PRIME_EXPLORER_URL is empty)"})
    assert client.get("/api/prime-agenda/state").json() == {"on": False}


BROKEN = upstream(busy())
@pytest.mark.parametrize("reply, code, said", [
    ((404, {"detail": "Not Found"}), 502, "a version that has no agenda yet"),
    ((503, {"detail": "agenda_unread: it does not parse"}), 503, "could not read the agenda: agenda_unread: it does not parse"),
    ("connect", 502, "does not answer"), ("read", 502, "does not answer"),
    ((200, "<html>"), 502, "does not understand"),
    ((200, {k: v for k, v in BROKEN.items() if k != "wakes_budget"}), 502, "does not understand"),
    ((200, {**BROKEN, "agenda": {}}), 502, "does not understand"), ((200, []), 502, "does not understand")])
def test_an_agenda_that_cannot_be_read_is_an_error_with_its_reason(hub, reply, code, said):
    client, mind = hub
    mind.reply = reply
    got = client.get("/api/prime-agenda/state")
    assert got.status_code == code and said in got.json()["detail"]


def test_regions_and_names_that_were_not_read_reach_the_page(hub, monkeypatch):
    client, mind = hub
    mind.reply = (200, upstream(busy(), regions_read=False))
    monkeypatch.setattr(mod.agenda_view, "WORDS_REFS_MAX", 2)
    got = client.get("/api/prime-agenda/state").json()
    assert got["regions_read"] is False and got["words_error"].startswith("only 2 of ")


def test_the_words_are_read_in_a_read_only_transaction_with_a_time_limit(monkeypatch):
    from scripts import pg_engine

    said = []

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        begin = connect = __enter__

        def execute(self, statement):
            said.append(str(statement))

        def execution_options(self, **kw):
            said.append(kw)
            return self

        def exec_driver_sql(self, sql):
            said.append(sql)
            return self

        def mappings(self):
            return [{"ref": DOCK, "words": "topic:the-dock"}]

    monkeypatch.setenv("POSTGRES_URI", "postgresql://nowhere/x")
    monkeypatch.setattr(pg_engine, "module_engine", lambda owner, uri: Conn())
    assert mod._read_words([DOCK, "want:100%s"]) == {DOCK: "the dock"}
    assert said[:3] == ["SET TRANSACTION READ ONLY", "SET LOCAL statement_timeout = 2000", {"no_parameters": True}] and "want:100%s" in said[3]
    monkeypatch.delenv("POSTGRES_URI")
    with pytest.raises(RuntimeError):     # never {} for a database that was not asked
        mod._read_words([DOCK])


def test_without_the_words_the_agenda_is_still_there_and_says_so(hub, monkeypatch):
    client, _ = hub
    def down(refs):
        raise RuntimeError("no database")
    monkeypatch.setattr(mod, "_read_words", down)
    got = client.get("/api/prime-agenda/state").json()
    assert got["words_error"] == "RuntimeError" and "referent 11111111" in got["threads"][0]["findings"][0]["label"]


def test_an_answer_goes_to_prime_as_it_was_given(hub):
    client, mind = hub
    mind.reply = (200, {"answered": True, "action": "narrow", "about": "a/b", "saved": False, "epoch": "e", "seq": 4})
    body = {"action": "narrow", "reason": "only the dock", "avoid_refs": [DOCK], "domains": ["memory"]}
    got = client.post("/api/prime-agenda/id-003/answer", json=body, headers=PAGE)
    assert got.status_code == 200 and got.json()["saved"] is False
    assert mind.asked == [("POST", "/agenda/id-003/answer", {"action": "narrow", "reason": "only the dock", "item_ids": [], "with_thread_id": None,
                                                              "prefer_refs": [], "avoid_refs": [DOCK], "domains": ["memory"]})]


@pytest.mark.parametrize("reply, code, said", [
    ((409, {"detail": "only a region that changed can be accepted as normal"}), 409, "only a region that changed can be accepted as normal"),
    ((404, {"detail": "no thread and no look has that id"}), 404, "no thread and no look has that id"),
    ((404, {"detail": "Not Found"}), 502, "a version that has no agenda yet"),
    ((404, {"detail": "the agenda is off (PRIME_EXPLORER_URL is empty)"}), 409, "switched off, so it takes no answer"),
    ((403, {"detail": "only Juniper answers here"}), 502, "did not take the answer: only Juniper answers here"),
    ((503, {"detail": "agenda_unread: x"}), 503, "did not take the answer: agenda_unread: x"),
    ("connect", 502, "nothing was sent"), ("read", 504, "cannot say whether your answer was taken")])
def test_a_refusal_comes_back_with_its_reason(hub, reply, code, said):
    client, mind = hub
    mind.reply = reply
    got = client.post("/api/prime-agenda/id-003/answer", json={"action": "keep"}, headers=PAGE)
    assert got.status_code == code and said in got.json()["detail"]


def test_only_a_hub_page_on_the_tailnet_answers(hub):
    client, mind = hub
    url = "/api/prime-agenda/id-003/answer"
    assert client.post(url, json={"action": "keep"}).status_code == 403
    assert client.post(url, content='{"action": "keep"}', headers={**PAGE, "content-type": "text/plain"}).status_code in (403, 422)
    for host in ("172.18.0.7", "192.168.1.20"):  # a container that knows the header, and the LAN
        other = caller(client.hub, host)
        assert other.post(url, json={"action": "keep"}, headers=PAGE).status_code == 403
        assert other.get("/api/prime-agenda/state").status_code == 403
    assert client.post(url, json={"action": "approve"}, headers=PAGE).status_code == 422
    assert client.post(url, json={"action": "keep", "by": "prime"}, headers=PAGE).status_code == 422
    assert mind.asked == []


def test_the_page_loads_the_panel_and_hub_serves_the_routes():
    page = (HUB / "templates" / "index.html").read_text(encoding="utf-8")
    for wanted in ('id="primeAgendaOpenBtn"', 'id="primeAgendaPill"', 'id="primeAgendaModalRoot"', 'id="primeAgendaModalBackdrop"', 'id="primeAgendaModalClose"',
                   'id="primeAgendaNotice"', 'id="primeAgendaBody"', "/static/js/prime-agenda.js"):
        assert page.count(wanted) == 1, wanted
    assert "app.include_router(prime_agenda_router)" in (HUB / "scripts" / "main.py").read_text(encoding="utf-8")


if __name__ == "__main__":     # writes the fixture anew
    from orion.prime import agenda_view
    from orion.schemas.agenda import PrimeAgendaV1
    agenda = PrimeAgendaV1.model_validate(upstream(busy())["agenda"])
    state = {"on": True, "wakes": True, "wakes_used": 3, "wakes_budget": 8, "findings_read_at": busy().as_of.isoformat(), "findings_error": None,
             "regions_read": True, **agenda_view.view(agenda, WORDS), "words_error": None}
    FIXTURE.write_text(json.dumps(jsonable_encoder(state), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
