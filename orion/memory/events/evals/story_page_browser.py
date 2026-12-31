"""Drive the story correction page in a real browser, at phone width, on invented stories.

    PYTHONPATH=. python -m orion.memory.events.evals.story_page_browser

A script and not a pytest: the memory tests run without a browser and may not skip. Exits 1 on the first wrong thing.
"""

from __future__ import annotations

import sys
import tempfile
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

from orion.memory.events import runner
from orion.memory.events.page import Page, make_server, new_token
from orion.memory.events.store import StoryPlan, lock
from orion.memory.events.tests.stories import GOLD, STORIES, Recorded, d
from orion.memory.events.tests.stories_on_disk import clone, ready


def check(ok: bool, what: str) -> None:
    print(("ok    " if ok else "WRONG ") + what)
    if not ok:
        sys.exit(1)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        inputs, gold = ready(Path(tmp) / "gold", locked=False)
        page_app = Page(inputs, gold, new_token())
        server = make_server(page_app, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}/{page_app.token}"
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 360, "height": 740})
        trouble: list[str] = []
        page.on("console", lambda m: trouble.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda err: trouble.append(str(err)))

        page.on("dialog", lambda box: box.accept())   # "leave without saving?"

        page.goto(base + "/")
        check(page.locator("tr").count() == 11, "the list shows ten stories")
        page.get_by_role("link", name="ferry", exact=True).click()
        check(page.evaluate("getComputedStyle(document.querySelector('.card')).borderRadius") == "8px", "the style is allowed to load")
        new = page.locator("[data-link]").last
        relation = new.locator("[data-rel]")
        check(not new.get_by_text("Whose meaning is it?").is_visible(), "a cause does not ask whose meaning it is")
        relation.select_option("meant")
        check(new.get_by_text("Whose meaning is it?").is_visible(), "a meaning does")
        for path in ("/", "/story/kiln", "/choose"):
            page.goto(base + path)
            check(page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), f"{path} fits a phone")

        first = clone(STORIES["saturday"], "-first")
        inputs.save(first)
        gold.save_plan(StoryPlan(story_id=first.story_id, part="tuning", group_first=True))
        page.goto(f"{base}/story/{first.story_id}")
        check(page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "the first grouping page fits a phone")
        for n in range(1, 5):
            page.get_by_label(f"Group for detail {n}").select_option("Event A")
        page.get_by_role("button", name="Save my grouping").click()
        check(page.get_by_text("One of the two, not both").is_visible() and gold.blank(first.story_id) is None, "causes she passed over are asked for")
        page.get_by_label("Cause 1, from").select_option(index=9)
        page.get_by_label("Cause 1, to").select_option("Event A")
        page.get_by_role("button", name="Save my grouping").click()
        page.wait_for_url(base + "/")
        check(len(gold.blank(first.story_id).causes) == 1, "a cause is saved before any draft")
        gold.remove(first.story_id)

        page.goto(base + "/story/ferry")
        page.get_by_label("Add an event").fill("A cold night")
        page.get_by_role("button", name="Save", exact=True).click()
        page.get_by_label("Event for detail 3").select_option(label="A cold night")
        page.get_by_role("button", name="This story is right").click()
        page.wait_for_url(base + "/")
        graph = gold.gold("ferry").graph
        moved = graph.event_of()[d("slept")]
        check(gold.gold("ferry").right and [e.title for e in graph.events if e.event_id == moved] == ["A cold night"],
              "a detail moved to a new event is saved and the story is marked right")

        page.goto(base + "/story/ferry")
        page.locator("input[name=lk0_quote]").fill("words nobody ever wrote here")
        page.get_by_role("button", name="Save", exact=True).click()
        check(page.get_by_text("is not in your messages").is_visible(), "a wrong quote is refused in plain words")
        check(page.locator("input[name=lk0_quote]").input_value() == "words nobody ever wrote here", "and what was typed is still there")

        gold.save_gold("ferry", GOLD["ferry"], right=True)
        lock(inputs, gold)
        runner.run(inputs, gold, "tuning", Recorded())   # the held-out stories wait for this
        runner.run(inputs, gold, "held_out", Recorded())
        page.goto(base + "/judge")
        save, left = page.get_by_role("button", name="Save these answers"), page.locator("p", has_text="Every card needs a tick").inner_text()
        save.click()
        check(page.locator("p", has_text="Every card needs a tick").inner_text() == left and not gold.judgements(), "a page with no ticks answers nothing")
        while save.count():
            for box in page.get_by_label("nothing in it is wrong").all():
                box.check()
            save.click()
        page.get_by_role("button", name="These are my answers").click()
        page.goto(base + "/")
        check(page.get_by_text("It passed.").is_visible(), "judging every answer gives the result")
        # Chromium logs the 400 the refused quote was answered with. Anything else is real trouble.
        check(not [t for t in trouble if "400" not in t], "no script or policy error in the console")
        browser.close()
        server.shutdown()
        server.server_close()
    print("story page: all good")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
