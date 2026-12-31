"""The Hub's container-changing route refuses callers from Docker networks (spec 2026-12-03, A1)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

HUB_ROOT = Path(__file__).resolve().parents[1]
if str(HUB_ROOT) not in sys.path:
    sys.path.insert(0, str(HUB_ROOT))

from scripts.docker_caller_guard import is_docker_network_caller, refuse_docker_network_caller  # noqa: E402


@pytest.mark.parametrize("host", ["172.18.0.7", "172.17.0.1", "172.24.0.3", "::ffff:172.18.0.7", None, "", "nonsense"])
def test_docker_and_unknown_callers_are_refused(host) -> None:
    assert is_docker_network_caller(host)
    with pytest.raises(HTTPException) as exc:
        refuse_docker_network_caller(SimpleNamespace(client=SimpleNamespace(host=host)))
    assert exc.value.status_code == 403


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "192.168.1.20", "100.92.216.81"])
def test_browser_callers_pass(host) -> None:
    assert not is_docker_network_caller(host)
    refuse_docker_network_caller(SimpleNamespace(client=SimpleNamespace(host=host)))


def test_no_client_is_refused() -> None:
    with pytest.raises(HTTPException):
        refuse_docker_network_caller(SimpleNamespace(client=None))


def test_container_bringup_route_calls_the_guard_first() -> None:
    src = (HUB_ROOT / "scripts" / "api_routes.py").read_text(encoding="utf-8")
    start = src.index("async def api_debug_container_bringup(")
    body = src[start:src.index("\n@router.", start)]
    assert "request: Request" in body.split("\n", 1)[0]
    guard = body.index("refuse_docker_network_caller(request)")
    assert guard < body.index("cortex_client.chat(")


def test_api_chat_refuses_direct_skill_dispatch_from_a_docker_network() -> None:
    import asyncio
    from types import SimpleNamespace

    import pytest
    from fastapi import HTTPException

    from scripts.api_routes import api_chat

    req = SimpleNamespace(client=SimpleNamespace(host="172.18.0.42"))
    for payload in ({"skill_runner_origin": True, "messages": [{"role": "user", "content": "Prune stopped containers."}]},
                    {"verbs": ["skills.runtime.docker_prune_stopped_containers.v1"], "messages": []}):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(api_chat(req, payload, None, None))
        assert exc.value.status_code == 403
