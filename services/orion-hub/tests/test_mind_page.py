"""Mind page wiring: the switch in the sky opens it, its assets exist, it only reads, and nothing on it is typed by hand."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

HUB = Path(__file__).resolve().parents[1]
REPO = HUB.parents[1]
PAGE = (HUB / "static" / "mind.html").read_text()
VIEW = (HUB / "static" / "js" / "mind-view.js").read_text()
SKY = (HUB / "static" / "inner-sky.html").read_text()
SKY_JS = (HUB / "static" / "js" / "inner-sky.js").read_text()


def test_the_page_loads_assets_that_exist_and_the_cores_before_the_module():
    tags = re.findall(r'<script[^>]+src="/static/([^"?]+)\?v=(\d+)"', PAGE)
    assert [t[0] for t in tags] == ["js/inner-sky-core.js", "js/mind-core.js", "js/mind-view.js"]
    for rel, _ in tags:
        assert (HUB / "static" / rel).is_file(), rel
    sky_core = re.search(r"inner-sky-core\.js\?v=(\d+)", SKY).group(1)
    assert dict(tags)["js/inner-sky-core.js"] == sky_core  # one browser cache entry for both pages


def test_the_view_only_reads_and_only_the_mind_view_routes():
    assert re.findall(r"fetch\(([^)]*)\)", VIEW) == ["'/api/mind-view/' + path"]
    assert "method:" not in VIEW and "WebSocket" not in VIEW
    routes = (HUB / "scripts" / "mind_view_routes.py").read_text()
    for name in set(re.findall(r"get\('([a-z]+)", VIEW)):
        assert re.search(rf'@router\.get\("/{name}["/]', routes), name


def test_no_part_title_or_join_is_typed_into_the_page():
    """The map file is the only source, so a new organ shows up without touching this page."""
    doc = yaml.safe_load((REPO / "config" / "integration" / "mind_map.yaml").read_text())
    for ident, part in doc["parts"].items():
        assert part["ask"] not in VIEW + PAGE, ident
        assert not re.search(rf"['\"]{re.escape(ident)}['\"]\s*:", VIEW), ident
    for _, _, what, _ in doc["joins"]:
        assert f"'{what}'" not in VIEW, what


def test_stored_text_is_never_put_in_as_html():
    assert "innerHTML" not in VIEW and "insertAdjacentHTML" not in VIEW and "outerHTML" not in VIEW


def test_a_shadowed_part_says_exactly_what_was_checked():
    assert VIEW.count("no declared reader, and none of its rows was cited in 28 days") == 2  # the panel and the key
    assert "nobody reads" not in VIEW.lower()


def test_the_switch_opens_mind_over_the_sky_and_stops_the_sky_drawing():
    assert 'id="viewSky"' in SKY and 'id="viewMind"' in SKY and 'id="cardMind"' in SKY
    src = re.search(r"MIND_SRC = '/static/([^?']+)\?v=\d+'", SKY_JS)
    assert src and (HUB / "static" / src.group(1)).is_file()
    assert "if (!skyAsleep) composer.render();" in SKY_JS
    assert "ev.source !== mindFrame.contentWindow" in SKY_JS and "ev.source !== window.parent" in VIEW


def test_every_message_between_the_two_pages_has_a_listener():
    for kind in set(re.findall(r"type: '(orion-mind:[a-z-]+)'", VIEW)):
        assert f"ev.data.type === '{kind}'" in SKY_JS, kind
    for kind in set(re.findall(r"type: '(orion-mind:[a-z-]+)'", SKY_JS)):
        assert f"ev.data.type === '{kind}'" in VIEW, kind


def test_what_was_asked_while_mind_loads_is_not_dropped():
    """The frame cannot hear before its module ran. It says when it can, after the map is drawn, and the sky then answers."""
    assert VIEW.index("build(); resize()") < VIEW.index("type: 'orion-mind:ready'")
    ready = next(line for line in SKY_JS.splitlines() if "=== 'orion-mind:ready'" in line)
    assert "'orion-mind:shown', on: mindShown" in ready and "mindAsked" in ready


def test_every_element_the_script_asks_for_is_on_the_page():
    made_by_script = {"beats"}
    for ident in set(re.findall(r"\$\('([A-Za-z]+)'\)", VIEW)) - made_by_script:
        assert f'id="{ident}"' in PAGE, ident
