"""The tidier Hub home in a real browser: pop-ups, keyboard, large view, and a running turn.

The real templates/index.html and scripts in headless Chromium. Every /api/* call is answered
here, so no Hub, bus or database is touched.
"""
from __future__ import annotations

import json
import mimetypes
import re
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright  # noqa: E402

HUB = Path(__file__).resolve().parents[1]
API = {
    "/api/world-pulse/latest": {"run": {"run_id": "r1", "status": "published"}, "digest": {"date": "2026-12-22", "items": [
        {"category": "science", "title": f"[Story {i}]", "summary": "[Summary]", "why_it_matters": "[Why]"} for i in range(3)]}},
    "/api/asks": {"ok": True, "asks": [
        {"ask_id": f"a{i}", "question": f"[Question {i}]", "source_kind": "memory_confirmation", "source_ref": "x",
         "memory_statement": "s", "created_at": "2026-12-22T12:00:00+00:00"} for i in range(2)]},
    "/api/session": {"session_id": "smoke"},
}


def _handle(route, api=API):
    path = re.sub(r"^https?://[^/]+", "", route.request.url).split("?")[0]
    if path == "/":
        html = (HUB / "templates" / "index.html").read_text(encoding="utf-8").replace("{{NOTIFY_TOAST_SECONDS}}", "8")
        return route.fulfill(body=re.sub(r"\{\{\w+\}\}", "", html), content_type="text/html")
    if path.startswith("/static/") and (HUB / path[1:]).is_file():
        return route.fulfill(body=(HUB / path[1:]).read_bytes(), content_type=mimetypes.guess_type(path)[0] or "text/plain")
    if path in api:
        return route.fulfill(body=json.dumps(api[path]), content_type="application/json")
    return route.fulfill(status=503, body="{}", content_type="application/json")


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


def _open(browser, width: int, height: int, clock: bool = False, **more):
    api = {**API, **{f"/api/{k}": v for k, v in more.items()}}
    page = browser.new_page(viewport={"width": width, "height": height})
    if clock:
        page.clock.install()
    sockets: list = []
    page.route_web_socket("**/ws", lambda ws: sockets.append(ws))
    # Tailwind is the page's layout; everything else outside stays unreached.
    page.route(re.compile(r"^(?!http://hub\.test).*"), lambda r: r.continue_() if "cdn.tailwindcss.com" in r.request.url
               else r.fulfill(status=204, body=""))
    page.route("http://hub.test/**", lambda r: _handle(r, api))
    page.goto("http://hub.test/", wait_until="domcontentloaded")
    page.wait_for_function("n => document.getElementById('hubAsksCount').textContent === n", arg=str(len(api["/api/asks"]["asks"])))
    page.wait_for_function("() => getComputedStyle(document.getElementById('hubTopBar')).height === '56px'")
    return page, sockets


def _focus_inside(page, selector: str) -> bool:
    return page.evaluate("s => document.querySelector(s).contains(document.activeElement)", selector)


def test_pop_ups_hold_the_keyboard_and_give_focus_back(browser):
    page, _ = _open(browser, 1440, 1000)
    bell = page.locator('[data-hub-pop-open="hubPopNotifications"]')
    bell.click()
    for key in ("Shift+Tab", "Tab", "Tab", "Tab", "Tab", "Tab"):
        page.keyboard.press(key)
        assert _focus_inside(page, "#hubPopNotifications"), key
    # An older modal on top takes Escape for itself; the pop-up under it stays.
    page.evaluate("""() => { const n = document.createElement('div'); n.id = 'olderModal';
        n.style.cssText = 'position:fixed;inset:0;z-index:50'; document.body.appendChild(n); }""")
    page.keyboard.press("Escape")
    assert page.locator("#hubPopNotifications").is_visible()
    page.evaluate("() => document.getElementById('olderModal').remove()")
    page.keyboard.press("Escape")
    assert not page.locator("#hubPopNotifications").is_visible()
    assert page.evaluate("() => document.activeElement.getAttribute('data-hub-pop-open')") == "hubPopNotifications"
    # The notify settings drawer lies lower than the pop-ups: opening it closes the tray.
    bell.click()
    page.click("#settingsOpenButton")
    assert not page.locator("#hubPopNotifications").is_visible()
    page.wait_for_timeout(500)
    page.click("#settingsPanel button >> nth=0")
    page.close()


def test_a_story_goes_into_the_chat_box_and_is_not_sent(browser):
    page, sockets = _open(browser, 1440, 1000)
    page.wait_for_function("() => document.getElementById('hubTickerAll').textContent === 'Read all 3'")
    page.click("#hubTickerAll")
    page.locator("#hubPulseCards article").nth(1).get_by_role("button", name="Ask Orion about this").click()
    assert page.locator("#chatInput").input_value() == "> World Pulse (run r1): [Story 1]\n> [Summary]\n\n"
    assert not page.locator("#hubPopPulse").is_visible()
    assert "World Pulse" not in page.locator("#conversation").inner_text()
    page.close()


def test_asks_open_large_and_close_back_into_the_page(browser):
    page, _ = _open(browser, 1440, 1000)
    page.click("#hubAsksButton")
    assert page.locator("#hubDecks").get_attribute("aria-modal") == "true"
    assert page.locator("#visionAsksList [data-ask-id]").count() == 2
    page.keyboard.press("Shift+Tab")
    assert _focus_inside(page, "#hubDecks")
    page.keyboard.press("Escape")
    assert page.locator("#hubDecks").get_attribute("aria-modal") is None
    page.close()


@pytest.mark.parametrize("width", [1440, 390])
def test_orions_own_question_counts_and_stands_above_the_checks(browser, width):
    mine = {"ask_id": "q1", "question": "[Which kettle?]", "source_kind": "wonder_question", "source_ref": "wonder_sitting:x", "has_guess": True}
    page, _ = _open(browser, width, 900, asks={"ok": True, "asks": [mine]})  # the badge says 1 with no check open
    assert page.locator('[data-hub-tile="asks"] [data-hub-tile-count]').text_content() == "1"
    page.close()
    page, _ = _open(browser, width, 900, asks={"ok": True, "asks": [mine, *API["/api/asks"]["asks"]]})  # 3
    page.click("#hubAsksButton")
    own, check = page.locator('#ownQuestionsList [data-ask-id="q1"]').bounding_box(), page.locator('[data-ask-id="a0"]').bounding_box()
    assert own["y"] + own["height"] <= check["y"]
    page.close()


def test_a_running_turn_shows_stop_beside_send_and_a_dot_on_the_menu(browser):
    page, sockets = _open(browser, 1440, 1000)
    page.wait_for_timeout(500)
    page.fill("#chatInput", "[test]")
    page.click("#sendButton")
    page.wait_for_selector("#stopButton", state="visible")
    stop, send = page.locator("#stopButton").bounding_box(), page.locator("#sendButton").bounding_box()
    assert stop["x"] + stop["width"] <= send["x"] and abs(stop["y"] - send["y"]) < 8
    sockets[-1].send(json.dumps({"kind": "turn_started", "correlation_id": "c1"}))
    page.wait_for_selector("#hubChatMoreButton.has-live")
    page.click("#hubChatMoreButton")
    assert page.locator("#cockpitLiveButton").is_visible()
    page.close()


def test_a_phone_keeps_the_section_launcher_when_orion_has_messages(browser):
    page, _ = _open(browser, 360, 800)
    page.evaluate("() => { const n = document.getElementById('orionMessagesBadge'); n.classList.remove('hidden'); n.textContent = 'Orion 50'; }")
    assert page.evaluate("() => document.documentElement.scrollWidth") <= 360
    boxes = page.evaluate("""() => ['hubTabLauncherButton', 'hubCountAttention', 'hubCountSchedules'].map(id => {
        const r = document.getElementById(id).getBoundingClientRect(); return [r.left, r.right]; })""")
    assert boxes[0][0] >= 0 and boxes[0][1] <= boxes[1][0] and boxes[2][1] <= 360, boxes
    page.locator("#hubTabLauncherButton").click()
    assert page.locator("#hubTabLauncherModal").is_visible()
    page.close()


NOTE = {"notification_id": "n1", "event_kind": "system.note", "severity": "info", "title": "[Note]", "body_text": "[Body]",
        "created_at": "2026-12-22T12:00:00+00:00"}
WAITING = {"attention_id": "at1", "reason": "[Reason]", "message": "[Message]", "severity": "info", "created_at": "2026-12-22T12:00:00+00:00"}


def _count(page, which: str) -> str:
    return page.locator(f"#hubCount{which}").inner_text()


def test_a_list_that_did_not_load_is_unknown_and_not_zero(browser):
    page, _ = _open(browser, 1440, 1000)
    page.wait_for_function("() => !/^Loading/.test(document.getElementById('scheduleInventoryStatus').textContent)")
    assert [_count(page, w) for w in ("Attention", "Notifications", "Schedules")] == ["–", "–", "–"]
    page.close()
    page, _ = _open(browser, 1440, 1000, attention=[], notifications=[NOTE])
    page.wait_for_function("() => document.getElementById('hubCountAttention').textContent === '0'")
    page.wait_for_function("() => document.getElementById('hubCountNotifications').textContent === '1'")
    page.close()


def test_the_bell_does_not_keep_a_filter_after_its_tray_closes(browser):
    page, _ = _open(browser, 1440, 1000, notifications=[NOTE])
    page.wait_for_function("() => document.getElementById('hubCountNotifications').textContent === '1'")
    page.click('[data-hub-pop-open="hubPopNotifications"]')
    page.select_option("#notificationFilter", "critical")
    page.wait_for_function("() => document.getElementById('hubCountNotifications').textContent === '0'")
    page.keyboard.press("Escape")
    page.wait_for_function("() => document.getElementById('hubCountNotifications').textContent === '1'")
    page.close()


def test_open_chat_from_another_tab_puts_the_cursor_in_the_chat_box(browser):
    page, _ = _open(browser, 1440, 1000, attention=[WAITING])
    page.evaluate("() => { location.hash = 'memory'; }")
    page.wait_for_selector("#chatInput", state="hidden")
    page.click('[data-hub-pop-open="hubPopAttention"]')
    page.locator("#attentionList").get_by_role("button", name="Open chat").click()
    page.wait_for_function("() => document.activeElement === document.getElementById('chatInput')")
    assert not page.locator("#hubPopAttention").is_visible()
    page.close()


def test_a_tall_third_question_is_not_cut_off(browser):
    asks = [{**API["/api/asks"]["asks"][0], "ask_id": f"a{i}", "memory_statement": "[Line]\n" * (60 if i == 2 else 1)} for i in range(3)]
    asks[2]["question"] = "[Long question] " * 200
    page, _ = _open(browser, 1440, 1000, asks={"ok": True, "asks": asks})
    tall, box, inline = page.evaluate("""() => { const l = document.getElementById('visionAsksList');
        return [Math.max(...[...l.children].map(c => c.offsetHeight)), l.clientHeight, l.style.maxHeight]; }""")
    assert inline, "vision-asks.js no longer caps its list, so this test proves nothing"
    assert tall > float(inline.removesuffix("px")) and box >= tall, (tall, box, inline)
    page.close()


def test_a_redrawn_card_keeps_its_reading_place(browser):
    page, _ = _open(browser, 1440, 1000)
    page.click('[data-hub-tile="projects"]')
    draw = """() => { const l = document.getElementById('projectsList'); l.replaceChildren();
        for (let i = 0; i < 9; i++) { const c = document.createElement('div'); c.setAttribute('data-project-id', 'p' + i);
          const t = document.createElement('div'); t.style.height = '1200px'; c.appendChild(t); l.appendChild(c); } }"""
    page.evaluate(draw)
    page.evaluate("() => { const l = document.getElementById('projectsList'); l.scrollLeft = 400; l.children[1].scrollTop = 150; }")
    page.wait_for_timeout(200)
    page.evaluate(draw)
    page.wait_for_timeout(200)
    assert page.evaluate("() => [...document.getElementById('projectsList').children].map(c => c.scrollTop)")[:3] == [0, 150, 0]
    assert page.evaluate("() => document.getElementById('projectsList').scrollLeft") > 0
    page.close()


def test_a_failed_run_keeps_the_last_headlines(browser):
    page, _ = _open(browser, 1440, 1000)
    page.wait_for_function("() => document.getElementById('hubTickerAll').textContent === 'Read all 3'")
    page.click("#hubTickerAll")
    page.click("#worldPulseRunButton")  # POST /api/world-pulse/run answers 503
    page.wait_for_function("() => document.getElementById('worldPulseStatus').textContent === 'World pulse run failed.'")
    assert page.locator("#hubTickerAll").inner_text() == "Read all 3"
    assert page.locator("#hubPulseCards article").count() == 3
    page.close()


def test_a_page_left_open_picks_up_the_next_run(browser):
    pulse = json.loads(json.dumps(API["/api/world-pulse/latest"]))
    page, _ = _open(browser, 1440, 1000, clock=True, **{"world-pulse/latest": pulse})
    headlines = page.locator("#hubTickerTrack")
    page.wait_for_function("() => document.getElementById('hubTickerAll').textContent === 'Read all 3'")
    page.click("#hubTickerAll")
    pulse["run"]["run_id"] = "r2"
    pulse["digest"]["items"] = [{"category": "science", "title": "[Newer story]"}]
    with page.expect_response("**/api/world-pulse/latest"):
        page.clock.fast_forward(31 * 60 * 1000)
    page.wait_for_timeout(200)
    assert "[Story 0]" in headlines.inner_text(), "the stories changed under an open reader"
    page.keyboard.press("Escape")
    with page.expect_response("**/api/world-pulse/latest"):
        page.clock.fast_forward(31 * 60 * 1000)
    page.wait_for_function("() => document.getElementById('hubTickerTrack').textContent.includes('[Newer story]')")
    # The service is away at the next look: the headlines stay.
    page.route("**/api/world-pulse/latest", lambda r: r.fulfill(status=503, body="{}"))
    with page.expect_response("**/api/world-pulse/latest"):
        page.clock.fast_forward(31 * 60 * 1000)
    page.wait_for_timeout(200)
    assert "[Newer story]" in headlines.inner_text()
    page.close()


def test_every_tile_shows_the_number_of_what_its_card_loaded(browser):
    """The numbers are read from sentences the other modules write. A reworded sentence must fail here."""
    def rows(n, **same):
        return [{k: v.format(i=i) if isinstance(v, str) else v for k, v in same.items()} for i in range(n)]

    page, _ = _open(
        browser, 1440, 1000,
        chores={"ok": True, "cards": [{"number": i, "title": "[Chore]", "column": "done" if i > 4 else "open"} for i in range(1, 7)],
                "my_order": [1, 2, 3, 4], "prime_order": [1, 2, 3, 4], "orion_overrode": [2]},
        people={"ok": True, "people": rows(3, person_id="p{i}", name="[Person]", status="active") + rows(2, person_id="n{i}", name="[Name]", status="not_a_person")
                + rows(2, person_id="c{i}", name="[Animal]", status="active", role="animal")},
        sitting={"ok": True, "open": {"sitting_id": "s1", "total": 51, "answered": 14, "last_answered": None}},
        **{"memory-pages": {"ok": True, "pages": rows(6, slug="s{i}", concept_id="[Page]")}},
        wiki={"ok": True, "wiki_dir_present": True, "pages": [
            {"slug": "draft-a", "title": "[Draft A]", "version": 1, "updated_at": "2026-12-27T01:00:00Z", "archived": False, "stale": False, "opens": 1},
            {"slug": "draft-b", "title": "[Draft B]", "version": 1, "updated_at": "2026-11-01T00:00:00Z", "archived": True, "stale": False, "opens": 0},
        ]},
        **{"wiki/draft-a": {"ok": True, "slug": "draft-a", "title": "[Draft A]", "version": 1, "updated_at": "2026-12-27T01:00:00Z",
                            "archived": False, "stale": False, "opens": 1, "body": "[Draft A body]", "links": [], "missing": [],
                            "versions": [{"version": 1, "written_at": "2026-12-27T01:00:00Z", "bytes": 40}]}},
        projects={"ok": True, "generated_at": "2026-12-22T12:00:00+00:00", "projects":
                  rows(3, project_id="p{i}", title="[Project]", status="active", plan={"status": "missing"}) + rows(1, project_id="e{i}", title="[Ended]", status="finished", plan={"status": "missing"})},
        wants={"ok": True, "active": 119, "shown_cap": 8, "wants": rows(8, want_id="w{i}", words="[Want]", status="active")},
        shown={"ok": True, "enabled": True, "changed": 1, "history_total": 3, "current": [], "history": [], "always_stay": []},
        **{"way-round": {"ok": True, "enabled": True, "status": "Newest first.", "trips": rows(2, id="t{i}", when="[When]", parts=[]), "unread": []}},
        **{"self-tests": {"ok": True, "enabled": True, "open": 1, "tests": []}},
        arcs={"ok": True, "day": "2026-12-25", "written_at": "2026-12-25T13:00:00Z", "stale": False, "notes": [],
              "sources": {"github": {"status": "ok"}, "universe": {"status": "ok"}},
              "payload": {"day": "2026-12-25",
                          "main_arcs": [{"spec": "docs/superpowers/specs/a.md", "status": "open", "left": [], "session_running": False},
                                        {"spec": "docs/superpowers/specs/b.md", "status": "open", "left": [], "session_running": True}],
                          "arcs": [{"spec": "docs/superpowers/specs/a.md", "status": "open", "session_running": False,
                                    "prs": [], "sessions": [], "done": [], "left": [], "shared_with": []},
                                   {"spec": "docs/superpowers/specs/b.md", "status": "open", "session_running": True,
                                    "prs": [], "sessions": [], "done": [], "left": [], "shared_with": []}],
                          "no_spec": {"prs": [], "sessions": []}, "unmatched_sessions": [], "cuts": []}},
        pursuits={"live": rows(2, pursuit_id="q{i}", words="[Pursuit]", state="open"), "resting": rows(1, pursuit_id="r{i}", words="[Pursuit]", state="paused"), "ended": [], "turns_start_by_themselves": False},
    )
    want = {"asks": "2", "chores": "4", "people": "5", "sitting": "37", "pages": "6", "wiki": "1", "projects": "3", "arcs": "2", "wants": "119", "shown": "1", "round": "2", "selftests": "1", "pursuits": "2"}
    read = "() => Object.fromEntries([...document.querySelectorAll('[data-hub-tile]')].map(t => [t.dataset.hubTile, t.querySelector('[data-hub-tile-count]').textContent]))"
    page.wait_for_timeout(1000)
    assert page.evaluate(read) == want
    # With the ended ones unfolded, counting cards would say 4: only the sentence says 3.
    page.click('[data-hub-tile="projects"]')
    page.locator("#projectsList").get_by_text("Ended projects (1)").click()
    page.wait_for_selector('#projectsList [data-project-id="e0"]')
    assert page.evaluate(read) == want
    page.click('[data-hub-tile="wiki"]')
    page.wait_for_selector('#wikiDetail [data-wiki-body="draft-a"]')
    assert page.locator("#wikiCard").is_visible()
    assert "[Draft A body]" in page.locator("#wikiDetail").inner_text()
    page.click('[data-hub-tile="arcs"]')
    page.wait_for_selector('#arcsList [data-arc-id="docs/superpowers/specs/a.md"]')
    assert page.locator("#arcsCard").is_visible()
    assert page.locator("#arcsStatus").inner_text().startswith("2 arcs in play.")
    page.close()


def test_a_ticker_with_no_run_says_so(browser):
    page, _ = _open(browser, 1440, 1000, **{"world-pulse/latest": {"run": {"run_id": "r9", "status": "failed"}, "digest": {"items": []}}})
    page.wait_for_function("() => document.getElementById('worldPulseStatus').textContent.startsWith('Run r9')")
    assert page.locator("#hubTickerTrack").inner_text() == "The World Pulse of an unknown day has no stories."
    page.close()


@pytest.mark.parametrize("width", [1440, 360])
def test_nothing_lies_over_the_camera_picture(browser, width):
    page, _ = _open(browser, width, 1000)
    picture = page.locator("#visionDockedContainer").bounding_box()
    for part in (".hub-vision-stage h2", ".hub-vision-controls"):
        box = page.locator(part).bounding_box()
        assert box["y"] + box["height"] <= picture["y"], (part, box, picture)
    page.close()


def test_scratch_wiki_shelf_lists_opens_switches_versions_and_shows_archived(browser):
    hostile = '<img src=x onerror="window.__wikiXss=1">'
    nested = "emergence-case-studies/draft-a"
    page, _ = _open(
        browser, 1440, 1000,
        wiki={"ok": True, "wiki_dir_present": True, "folders": ["emergence-case-studies"], "pages": [
            {"slug": nested, "folder": "emergence-case-studies", "title": "[Draft A]", "version": 2,
             "updated_at": "2026-12-27T02:00:00Z", "archived": False, "stale": False, "opens": 3},
            {"slug": "draft-b", "folder": "", "title": hostile, "version": 1, "updated_at": "2026-12-27T01:00:00Z",
             "archived": False, "stale": False, "opens": 1},
            {"slug": "draft-old", "folder": "", "title": "[Archived Note]", "version": 1, "updated_at": "2026-11-01T00:00:00Z",
             "archived": True, "stale": False, "opens": 0},
        ]},
        **{
            f"wiki/{nested}": {
                "ok": True, "slug": nested, "folder": "emergence-case-studies", "title": "[Draft A]", "version": 2,
                "updated_at": "2026-12-27T02:00:00Z", "archived": False, "stale": False, "opens": 3,
                "body": "[Draft A v2 body]", "links": ["missing-slug"], "missing": ["missing-slug"],
                "versions": [
                    {"version": 1, "written_at": "2026-12-26T02:00:00Z", "bytes": 32},
                    {"version": 2, "written_at": "2026-12-27T02:00:00Z", "bytes": 48},
                ],
            },
            f"wiki/{nested}/versions/1": {
                "ok": True, "slug": nested, "folder": "emergence-case-studies", "title": "[Draft A v1]", "version": 1,
                "updated_at": "2026-12-26T02:00:00Z", "body": "[Draft A v1 older body]",
                "links": [], "missing": [],
            },
            "wiki/draft-b": {
                "ok": True, "slug": "draft-b", "folder": "", "title": hostile, "version": 1,
                "updated_at": "2026-12-27T01:00:00Z", "archived": False, "stale": False, "opens": 1,
                "body": "Body with " + hostile, "links": [nested], "missing": [],
                "versions": [{"version": 1, "written_at": "2026-12-27T01:00:00Z", "bytes": 40}],
            },
            "wiki/draft-old": {
                "ok": True, "slug": "draft-old", "folder": "", "title": "[Archived Note]", "version": 1,
                "updated_at": "2026-11-01T00:00:00Z", "archived": True, "stale": False, "opens": 0,
                "body": "[Archived body text]", "links": [], "missing": [],
                "versions": [{"version": 1, "written_at": "2026-11-01T00:00:00Z", "bytes": 35}],
            },
        },
    )
    page.click('[data-hub-tile="wiki"]')
    page.wait_for_selector(f'#wikiDetail [data-wiki-body="{nested}"]')
    assert page.locator("#wikiStatus").inner_text() == "2 scratch pages (1 archived)."
    assert page.locator('#wikiList [data-wiki-folder="emergence-case-studies"]').count() == 1
    assert page.locator('#wikiList [data-wiki-slug]').count() == 2
    assert page.locator('#wikiList [data-wiki-slug="draft-old"]').count() == 0
    assert "[Draft A v2 body]" in page.locator("#wikiDetail").inner_text()
    assert "emergence-case-studies/" in page.locator("#wikiDetail").inner_text()
    assert "Missing links: missing-slug" in page.locator("#wikiDetail").inner_text()

    # Switch to v1 of nested page and confirm v1 body + cleared missing links, then back to v2.
    page.click('#wikiDetail [data-wiki-version="1"]')
    page.wait_for_function("() => document.getElementById('wikiDetail').innerText.includes('[Draft A v1 older body]')")
    assert "Missing links: missing-slug" not in page.locator("#wikiDetail").inner_text()
    page.click('#wikiDetail [data-wiki-version="2"]')
    page.wait_for_function("() => document.getElementById('wikiDetail').innerText.includes('[Draft A v2 body]')")

    # Open the second page in the list and verify hostile HTML stays literal text.
    page.click('#wikiList [data-wiki-slug="draft-b"]')
    page.wait_for_selector('#wikiDetail [data-wiki-body="draft-b"]')
    assert hostile in page.locator("#wikiDetail").inner_text()
    assert page.locator("#wikiCard img").count() == 0
    assert page.evaluate("() => Boolean(window.__wikiXss)") is False

    # Show archived pages and open the archived entry.
    page.click("#wikiShowArchived")
    page.wait_for_selector('#wikiList [data-wiki-slug="draft-old"]')
    page.click('#wikiList [data-wiki-slug="draft-old"]')
    page.wait_for_selector('#wikiDetail [data-wiki-body="draft-old"]')
    assert "[Archived body text]" in page.locator("#wikiDetail").inner_text()
    page.close()
