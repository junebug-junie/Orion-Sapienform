"""A FalkorDB crash is recorded once, with whose query it was (Orion's review of PR #5932, issue #5896)."""
from __future__ import annotations

import asyncio

import pytest
from test_stability import T0, _FakeRedis, _guardian

from app import service as service_module
from app.service import _docker_log
from app.stability import falkordb_crash_alert

NAME = "athena/orion-athena-falkordb"
KEY = "orion-athena-falkordb@abcdefabcdef"
# From the live crash of 2026-12-25 12:49:37Z: an idle connection of Orion's, and Hub's, being answered.
IDLE = ("id=22268 addr=172.18.0.35:46690 laddr=172.18.0.62:6379 fd=37 name= age=106 idle=106 flags=N db=0 sub=0 rbs=1024 rbp=0 "
        "obl=0 oll=0 omem=0 tot-mem=2304 events=r cmd=graph.RO_QUERY user=orion_curiosity redir=-1 resp=3 lib-name= lib-ver= io-thread=0")
HUB = ("id=22398 addr=172.18.0.1:52636 laddr=172.18.0.62:6379 fd=36 name= age=0 idle=0 flags=N db=0 sub=0 rbs=16384 rbp=16384 "
       "obl=0 oll=0 omem=232 tot-mem=17896 events=rw cmd=graph.RO_QUERY user=default redir=-1 resp=2 lib-name=redis-py lib-ver=5.2.1 io-thread=0")
# From redis-cli crashing a throwaway 4.24.1 server: another client still has a reply waiting (oll=49).
TYPED = ("id=64 addr=127.0.0.1:51614 laddr=127.0.0.1:6379 fd=15 name= age=0 idle=0 flags=N db=0 sub=0 rbs=16384 rbp=16384 obl=0 oll=0 "
         "omem=928 omem-shared=0 omem-unshared=0 tot-mem=18592 events=rw cmd=graph.RO_QUERY user=orion_curiosity redir=-1 resp=2 lib-name= lib-ver= io-thread=0")
WAITING = TYPED.replace("id=64", "id=62").replace("51614", "51600").replace("oll=0 omem=928", "oll=49 omem=1004696")


def _report(*clients: str) -> str:
    return "\n".join([
        "=== REDIS BUG REPORT START: Cut & paste starting from here ===",
        "1:M 25 Dec 2026 12:49:37.835 # ==> networking.c:2612 'c->reply_bytes == 0' is not true",
        *clients, "1:M 25 Dec 2026 12:49:39.500 * Ready to accept connections tcp"])


@pytest.mark.parametrize("log,says,reader", [
    (_report(IDLE, HUB, HUB), "answering a service (redis-py 5.2.1, login default, from 172.18.0.1:52636)", "172.18.0.1:52636"),
    (_report(WAITING, TYPED), "Orion's own graph login", "127.0.0.1:51614"),
    (_report(TYPED.replace("orion_curiosity", "default")), "typed by hand", "127.0.0.1:51614"),
    (_report(IDLE), "does not name one reader (0 fit)", None),
    (_report(HUB, TYPED), "does not name one reader (2 fit)", None),
    ("Ready to accept connections tcp", "no crash report", None),
    (None, "could not be read", None),
])
def test_the_card_names_whose_query_it_was_or_says_it_cannot(log, says, reader):
    (alert,) = falkordb_crash_alert(NAME, 37, 38, log)
    assert says in alert.message and alert.context.get("reader_addr") == reader
    assert alert.key.endswith(":38")


def test_the_last_report_in_the_log_is_the_one_read():
    (alert,) = falkordb_crash_alert(NAME, 37, 39, _report(HUB) + "\n" + _report(TYPED))
    assert alert.context["reader_user"] == "orion_curiosity" and alert.context["restarts"] == 2


@pytest.mark.parametrize("log", [_report(HUB), OSError("docker socket missing")])
def test_each_crash_is_one_card_and_an_old_count_is_none(monkeypatch, log):
    counts = {KEY: 37, "orion-athena-hub@111111111111": 5}
    guardian, attention = _guardian(monkeypatch, bus_redis=_FakeRedis(), falkordb=_FakeRedis(graph_count=1), restart_counts=counts)
    guardian.settings.falkordb_uri = "redis://orion-athena-falkordb:6379"
    asked = []

    async def fake_log(container_id, *, since):
        asked.append((container_id, since))
        if isinstance(log, Exception):
            raise log
        return log

    monkeypatch.setattr(service_module, "_docker_log", fake_log)

    def cards():
        return [e for e in attention.events if e["context"]["event"] == "falkordb_crash"]

    asyncio.run(guardian.run_stability_checks(T0))
    assert cards() == [] and asked == []  # 37 restarts from before the guardian looked
    counts[KEY] = 38
    asyncio.run(guardian.run_stability_checks(T0 + 60))
    asyncio.run(guardian.run_stability_checks(T0 + 120))
    assert len(cards()) == 1 and asked == [("abcdefabcdef", T0 - 60)]
    counts[KEY] = 39  # a second crash the same hour is its own card
    asyncio.run(guardian.run_stability_checks(T0 + 180))
    assert len(cards()) == 2
    del counts[KEY]
    counts["orion-athena-falkordb@222222222222"] = 0  # made again by a deploy
    asyncio.run(guardian.run_stability_checks(T0 + 240))
    assert len(cards()) == 2


def test_docker_log_reads_the_engine_api():
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/containers/abc/logs" and request.url.params["since"] == "100"
        # The live header of Hub's line: its length, 0x177, ends in the letter "w".
        framed = [b"\x01\x00\x00\x00\x00\x00\x01w" + line.encode() + b"\n" for line in _report(IDLE, HUB).split("\n")]
        return httpx.Response(200, content=b"".join(framed))

    log = asyncio.run(_docker_log("abc", since=100.9, transport=httpx.MockTransport(handler)))
    assert log == _report(IDLE, HUB) + "\n"
    assert falkordb_crash_alert(NAME, 37, 38, log)[0].context["reader_addr"] == "172.18.0.1:52636"
