"""The tidier Hub home (2026-12-22): what sits where, and that the old controls all came along."""
from __future__ import annotations

import re
from pathlib import Path

HUB = Path(__file__).resolve().parents[1]
HTML = (HUB / "templates" / "index.html").read_text(encoding="utf-8")


def _between(start: str, end: str) -> str:
    return HTML.split(start, 1)[1].split(end, 1)[0]


def test_order_is_ticker_then_sky_and_chat_then_tiles_then_vision():
    marks = ['id="hubTabPanel"', 'id="hubTicker"', 'id="ekgDrawer"', 'id="conversation"', 'id="hubDecks"', 'id="visionSource"']
    at = [HTML.index(m) for m in marks]
    assert at == sorted(at)


def test_waiting_panels_live_in_pop_ups_outside_the_tab_panels():
    pops = _between('id="hubPopAttention"', 'id="appPanels"')
    for node in ("attentionList", "attentionDismissAllBtn", "notificationList", "notificationFilter", "settingsOpenButton",
                 "scheduleInventoryList", "scheduleFilter", "worldPulseDetails", "worldPulseRunButton"):
        assert f'id="{node}"' in pops, node
    bar = _between('id="hubTopBar"', 'id="runtimeActivityModal"')
    for pop in ("hubPopAttention", "hubPopNotifications", "hubPopSchedules"):
        assert f'data-hub-pop-open="{pop}"' in bar
        assert re.search(rf'id="{pop}"[^>]*role="dialog"[^>]* hidden>', HTML), pop
    assert 'id="orionMessagesBadge"' in bar


def test_every_tile_has_its_card_in_the_deck():
    decks = _between('id="hubDecks"', 'id="visionSource"')
    assert re.findall(r'data-hub-tile="(\w+)"', decks) == [
        "asks", "chores", "people", "sitting", "pages", "wiki", "projects", "arcs", "wants", "shown", "round", "selftests", "pursuits"]
    for card in ("visionAsksCard", "choresCard", "peopleCard", "sittingCard", "memoryPagesCard", "wikiCard", "projectsCard", "arcsCard", "wantsCard", "shownCard", "roundCard", "selfTestsCard", "pursuitsCard"):
        assert f'<div id="{card}"' in decks, card
    assert decks.index('id="memoryPagesCard"') < decks.index('id="wikiCard"') < decks.index('id="projectsCard"')
    assert decks.index('id="projectsCard"') < decks.index('id="arcsCard"') < decks.index('id="wantsCard"')
    assert 'id="wikiStatus"' in decks and 'id="wikiList"' in decks and 'id="wikiDetail"' in decks
    assert ">Orion's scratch wiki</h2>" in decks
    assert 'id="arcsStatus"' in decks and 'id="arcsList"' in decks
    assert ">Work in play</h2>" in decks


def test_no_element_id_is_used_twice_on_the_home():
    home = _between("<body", 'id="graph-workbench"')
    ids = re.findall(r'\sid="([^"]+)"', home)
    assert sorted(ids) == sorted(set(ids))


def test_assets_are_linked_with_the_cache_busting_version():
    assert '/static/css/hub-home.css?v={{HUB_UI_ASSET_VERSION}}' in HTML
    assert '<script src="/static/js/hub-home.js?v={{HUB_UI_ASSET_VERSION}}" defer></script>' in HTML
    # hub-home.js watches what app.js writes, so it has to be listening first.
    assert HTML.index("/static/js/hub-home.js") < HTML.index("/static/js/app.js")
    assert '<script src="/static/js/wiki.js?v={{HUB_UI_ASSET_VERSION}}" defer></script>' in HTML
    assert HTML.index("/static/js/memory-pages.js") < HTML.index("/static/js/wiki.js") < HTML.index("/static/js/projects.js")
    assert '<script src="/static/js/arcs.js?v={{HUB_UI_ASSET_VERSION}}" defer></script>' in HTML
    assert HTML.index("/static/js/projects.js") < HTML.index("/static/js/arcs.js") < HTML.index("/static/js/wants.js")
    css = (HUB / "static" / "css" / "hub-home.css").read_text(encoding="utf-8")
    assert '[data-deck="wiki"] > #wikiCard' in css
    assert '[data-deck="arcs"] > #arcsCard' in css
    rails = re.findall(r":is\(#visionAsksList[^)]*\)", css)
    assert rails, "deck card rail selector missing"
    for rail in rails:
        assert "#arcsList" not in rail
        assert "#wikiList" not in rail
        assert "#projectsList" in rail
