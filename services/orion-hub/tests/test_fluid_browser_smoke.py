"""Fluid on the real page, in the browsers Juniper uses: Firefox on her desk, Safari's engine on her phone.

The real templates/index.html and scripts; Hub is a mocked socket (test_hub_home_browser_smoke.py). Fluid is in the Mode
picker only while Hub offers it, and a deeper reply is a second bubble linked to the first.
Design: docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md.
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import Error, sync_playwright  # noqa: E402

from test_hub_home_browser_smoke import _open  # noqa: E402

FIRST, DEEP = "first-1", "deep-1"


@pytest.fixture(scope="module", params=["firefox", "webkit", "chromium"])
def browser(request):
    with sync_playwright() as p:
        try:
            b = getattr(p, request.param).launch()
        except Error as exc:
            pytest.skip(f"{request.param} can not start here: {str(exc).splitlines()[0]}")
        yield b
        b.close()


class _Hub:
    def __init__(self, browser, *, offers: bool, names_surfaces: bool = True) -> None:
        self.page, sockets = _open(browser, 1440, 1000)
        for _ in range(50):
            if sockets:
                break
            self.page.wait_for_timeout(100)
        self.ws, self.got = sockets[-1], []
        self.ws.on_message(lambda raw: self.got.append(json.loads(raw)))
        self.names_surfaces = names_surfaces
        self.offer(offers)

    def tell(self, **frame) -> None:
        self.ws.send(json.dumps(frame))
        self.page.wait_for_timeout(60)

    def offer(self, on: bool) -> None:
        self.tell(type="connection_ready", connection_id="c1", turn_closed_frames=True, turns_resumed_frames=True, fluid_enabled=on,
                  **({"surfaces": ["hub_desktop", "hub_embodiment"]} if self.names_surfaces else {}))

    def modes(self) -> list[str]:
        return self.page.eval_on_selector_all("#hubModeSelect option", "all => all.map(o => o.value)")

    def say(self, text: str) -> dict:
        self.page.fill("#chatInput", text)
        self.page.click("#sendButton")
        for _ in range(50):
            sent = [m for m in self.got if m.get("text_input") == text]
            if sent:
                return sent[0]
            self.page.wait_for_timeout(100)
        raise AssertionError(f"not sent: {self.got}")

    def bubbles(self) -> list[tuple[str, str]]:
        return [tuple(pair) for pair in self.page.eval_on_selector_all(
            "#conversation > [data-sender]",
            "all => all.map(n => [n.dataset.sender, n.querySelector('[data-message-body]').textContent.trim()])")]

    def note(self, reply_id: str) -> str | None:
        return self.page.evaluate("id => { const n = document.querySelector('[data-reply-to=\"' + id + '\"]'); "
                                  "return n && n.dataset.replyNote || null; }", reply_id)

    def live_clocks(self, reply_id: str) -> int:
        return self.page.locator(f'[data-reply-to="{reply_id}"] .om-turn-clock.is-running').count()


def test_fluid_is_in_the_picker_only_while_hub_offers_it(browser):
    hub = _Hub(browser, offers=False)
    assert "fluid" not in hub.modes()
    hub.offer(True)
    assert hub.modes()[:2] == ["orion", "fluid"]
    hub.offer(True)
    assert hub.modes().count("fluid") == 1
    hub.page.select_option("#hubModeSelect", "fluid")
    assert hub.page.evaluate("() => OrionHubChat.fluid()") is True
    # Hub came back with the switch off: her next message is an ordinary Orion one.
    hub.offer(False)
    assert "fluid" not in hub.modes() and hub.page.locator("#hubModeSelect").input_value() == "orion"
    assert hub.say("[hi]")["mode"] == "orion"
    hub.page.close()


def test_a_fluid_message_is_an_orion_message_with_another_mode(browser):
    hub = _Hub(browser, offers=True)
    plain = hub.say("[one]")
    hub.tell(kind="turn_closed", client_turn_id=plain["client_turn_id"], correlation_id=None, stopped=False)
    hub.page.select_option("#hubModeSelect", "fluid")
    fluid = hub.say("[two]")
    assert (plain["mode"], fluid["mode"]) == ("orion", "fluid")
    changes = {"text_input", "client_turn_id", "mode", "presence_context"}
    assert {k: v for k, v in plain.items() if k not in changes} == {k: v for k, v in fluid.items() if k not in changes}
    assert fluid["surface_context"]["surface"] == "hub_desktop"
    hub.page.close()


@pytest.mark.parametrize("deep_named_first", [True, False])
@pytest.mark.parametrize("revises", [True, False])
def test_the_deeper_reply_is_a_second_bubble_linked_to_the_first(browser, deep_named_first, revises):
    hub = _Hub(browser, offers=True)
    hub.page.select_option("#hubModeSelect", "fluid")
    sent = hub.say("[which bench?]")
    hub.tell(kind="turn_started", correlation_id=FIRST, client_turn_id=sent["client_turn_id"], mode="fluid")
    first = dict(type="final", correlation_id=FIRST, llm_response="[Bench two, I think.]", mode="fluid", turn_depth="thin_then_deep")
    deep_started = dict(kind="turn_started", correlation_id=DEEP, mode="orion", parent_correlation_id=FIRST)
    for frame in ([deep_started, first] if deep_named_first else [first, deep_started]):
        hub.tell(**frame)
    hub.tell(kind="turn_closed", client_turn_id=sent["client_turn_id"], correlation_id=FIRST, stopped=False)
    # The clock and the Stop of the deeper turn sit on the short reply, and she can write on.
    assert hub.live_clocks(FIRST) == 1
    assert hub.page.evaluate("() => OrionHubChat.ready()") is True
    hub.tell(type="final", correlation_id=DEEP, llm_response="[Bench one. I looked it up.]", mode="orion",
             parent_correlation_id=FIRST, revises_parent=revises)
    hub.tell(kind="turn_closed", correlation_id=DEEP, stopped=False)
    assert hub.bubbles() == [("You", "[which bench?]"), ("Orion", "[Bench two, I think.]"), ("Orion", "[Bench one. I looked it up.]")]
    assert hub.note(DEEP) == "after thinking further"
    assert hub.note(FIRST) == ("Orion revised this" if revises else None)
    assert hub.live_clocks(FIRST) == 0 and not hub.page.locator("#stopButton").is_visible()
    hub.page.close()


@pytest.mark.parametrize("names_surfaces", [True, False])
def test_the_embodiment_page_sends_fluid_too(browser, names_surfaces):
    """A page can be newer than its Hub. A Hub that does not name the panel would lose the turn's time and place."""
    hub = _Hub(browser, offers=False, names_surfaces=names_surfaces)
    hub.page.click("#embodimentOpenBtn")
    fluid = hub.page.locator('[data-emb="fluid"]')
    assert not fluid.is_visible()
    hub.page.keyboard.press("Escape")
    hub.offer(True)
    hub.page.click("#embodimentOpenBtn")
    fluid.check()
    assert hub.page.locator("#hubModeSelect").input_value() == "fluid"
    hub.page.fill('[data-emb="chat-input"]', "[what do you see?]")
    hub.page.click('[data-emb="send"]')
    for _ in range(50):
        if any(m.get("text_input") for m in hub.got):
            break
        hub.page.wait_for_timeout(100)
    [sent] = [m for m in hub.got if m.get("text_input")]
    assert (sent["text_input"], sent["mode"]) == ("[what do you see?]", "fluid")
    assert sent["surface_context"] == {"surface": "hub_embodiment" if names_surfaces else "hub_desktop", "input_modality": "typed"}
    hub.page.close()


@pytest.mark.parametrize("reloaded,kept", [(True, True), (True, False), (False, True)])
def test_a_page_that_comes_back_shows_what_the_deeper_reply_goes_on_from_once(browser, reloaded, kept):
    hub = _Hub(browser, offers=True)
    if not reloaded:    # only the socket went away
        hub.page.select_option("#hubModeSelect", "fluid")
        sent = hub.say("[which bench?]")
        hub.tell(type="final", correlation_id=FIRST, llm_response="[Bench two.]", mode="fluid", turn_depth="thin_then_deep")
        hub.tell(kind="turn_closed", client_turn_id=sent["client_turn_id"], correlation_id=FIRST, stopped=False)
    hub.tell(kind="turns_resumed", turns=[{"correlation_id": DEEP, "message": "[which bench?]", "mode": "orion",
                                           "sent_at": "2026-12-27T00:00:00+00:00", "attachments": [],
                                           "parent_correlation_id": FIRST, "first_reply": "[Bench two.]" if kept else None}])
    before = [("You", "[which bench?]")] + ([("Orion", "[Bench two.]")] if kept else [])
    assert hub.bubbles() == before and hub.live_clocks(FIRST) == int(kept)
    hub.tell(type="final", correlation_id=DEEP, llm_response="[Bench one.]", mode="orion", parent_correlation_id=FIRST,
             revises_parent=True)
    hub.tell(kind="turn_closed", correlation_id=DEEP, stopped=False)
    assert hub.bubbles() == [*before, ("Orion", "[Bench one.]")]
    # A correction is always said, on the first reply when it is there and on the deeper one when it is not.
    assert hub.note(FIRST) == ("Orion revised this" if kept else None)
    assert hub.note(DEEP) == ("after thinking further" if kept else "after thinking further: this corrects the first answer")
    hub.page.close()


def test_a_voice_message_hub_heard_and_lost_is_shown_once_and_hub_is_told(browser):
    hub = _Hub(browser, offers=True)
    lost = {"id": "u1", "client_turn_id": "from-another-page", "text": "[look left]", "heard_at": "2026-12-27T10:32:00+00:00"}
    hub.tell(kind="voice_unanswered", messages=[lost])
    hub.tell(kind="voice_unanswered", messages=[lost])    # Hub had not heard yet that it was shown
    [hers, said] = hub.bubbles()
    assert hers == ("You", "[look left]") and said[0] == "System"
    assert '"[look left]" was heard (' in said[1] and "not answered" in said[1]
    shown = [m["ids"] for m in hub.got if m.get("type") == "voice_unanswered_shown"]
    assert shown == [["u1"], ["u1"]]
    # Her words are on this page already: only the note is new, and it says plainly to send it again.
    sent = hub.say("[mine]")
    hub.ws.close()
    hub.page.wait_for_timeout(500)
    hub.page.evaluate("frame => socket.onmessage({data: JSON.stringify(frame)})",
                      {"kind": "voice_unanswered", "messages": [{**lost, "id": "u2", "client_turn_id": sent["client_turn_id"], "text": "[mine]"}]})
    after = hub.bubbles()
    assert after.count(("You", "[mine]")) == 1 and after[-1][0] == "System" and '"[mine]" was heard' in after[-1][1]
    hub.page.close()


def test_a_message_that_waited_for_the_next_socket_names_only_what_that_hub_knows(browser):
    """Hub was rolled back while she typed in the panel."""
    hub = _Hub(browser, offers=False)
    hub.page.click("#embodimentOpenBtn")
    assert hub.page.evaluate("() => forThisHub({surface_context: {surface: 'hub_embodiment'}}).surface_context.surface") == "hub_embodiment"
    hub.ws.close()
    for _ in range(80):    # the page's own reconnect; this Hub has not said yet what it knows
        if hub.page.evaluate("() => hubSurfaces.length") == 0:
            break
        hub.page.wait_for_timeout(100)
    assert hub.page.evaluate("() => forThisHub({surface_context: {surface: 'hub_embodiment'}}).surface_context.surface") == "hub_desktop"
    hub.page.close()
