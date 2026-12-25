from __future__ import annotations

import json
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from orion.autonomy.fetch_backends import firecrawl_search_backend

_HITS = [
    {"url": "https://example.com/a", "title": "A", "description": "desc a"},
    {"url": "https://example.com/b", "title": "B"},
]


async def _search(body: dict, seen: dict | None = None) -> dict:
    def _fake_urlopen(req, timeout=30.0):  # noqa: ARG001
        if seen is not None:
            seen["url"] = req.full_url
            seen["auth"] = req.get_header("Authorization")
        resp = MagicMock()
        resp.read.return_value = json.dumps(body).encode("utf-8")
        resp.__enter__ = MagicMock(return_value=resp)
        resp.__exit__ = MagicMock(return_value=False)
        return resp

    with patch("orion.autonomy.fetch_backends.urllib.request.urlopen", side_effect=_fake_urlopen):
        return await firecrawl_search_backend("gpu news", max_articles=2, api_key="test-key")


@pytest.mark.asyncio
async def test_v2_response_yields_urls_and_articles() -> None:
    """v2 nests hits under data["web"]. /v1/search answers http_410 (live 2026-12-25)."""
    seen: dict = {}
    result = await _search({"success": True, "data": {"web": _HITS}}, seen)

    assert seen == {"url": "https://api.firecrawl.dev/v2/search", "auth": "Bearer test-key"}
    assert result["success"] is True
    assert result["urls"] == ["https://example.com/a", "https://example.com/b"]
    assert result["articles"] == [
        {"url": "https://example.com/a", "title": "A", "description": "desc a"},
        {"url": "https://example.com/b", "title": "B", "description": ""},
    ]


@pytest.mark.asyncio
async def test_empty_search_is_not_an_error() -> None:
    """The live answer to a query with no hits is data={"web": []}."""
    result = await _search({"success": True, "data": {"web": []}})
    assert result == {"success": False, "urls": [], "articles": []}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "error"),
    [
        ({"results": _HITS, "news": []}, "unexpected_shape data=news,results"),
        ({"web": {"items": _HITS}}, "unexpected_shape data=web"),
        ({}, "unexpected_shape data="),
        (_HITS, "unexpected_shape data=list"),  # the retired v1 shape
        (None, "unexpected_shape data=NoneType"),
        ({"web": [{"link": "https://example.com/a"}]}, "unexpected_shape hits_without_url"),
    ],
)
async def test_changed_shape_is_an_error_not_an_empty_day(data, error, caplog) -> None:
    result = await _search({"success": True, "data": data})
    assert result == {"success": False, "error": error}
    assert f"firecrawl_search_failed error={error}" in caplog.text


@pytest.mark.asyncio
async def test_success_false_in_a_200_is_an_error() -> None:
    result = await _search({"success": False, "error": "out of credits"})
    assert result == {"success": False, "error": "api_error", "detail": "out of credits"}


@pytest.mark.asyncio
async def test_http_error_keeps_status_and_logs_the_reason(caplog) -> None:
    def _raise_http(*_args, **_kwargs):
        err = urllib.error.HTTPError("https://api.firecrawl.dev/v2/search", 410, "gone", {}, None)
        err.read = MagicMock(return_value=b'{"code":"ENDPOINT_REMOVED"}')
        raise err

    with patch("orion.autonomy.fetch_backends.urllib.request.urlopen", side_effect=_raise_http):
        result = await firecrawl_search_backend("gpu news", max_articles=2, api_key="bad")

    assert result["success"] is False
    assert result["error"] == "http_410"
    assert "ENDPOINT_REMOVED" in caplog.text


@pytest.mark.asyncio
async def test_error_without_a_message_still_has_a_name() -> None:
    with patch("orion.autonomy.fetch_backends.urllib.request.urlopen", side_effect=TimeoutError()):
        result = await firecrawl_search_backend("gpu news", max_articles=2, api_key="k")
    assert result == {"success": False, "error": "TimeoutError"}
