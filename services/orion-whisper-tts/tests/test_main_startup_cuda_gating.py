"""2026-08-26: `startup()` actually calls the boot-time CUDA guard and starts
the watchdog task, gated correctly on `tts_use_gpu`.

`_require_cuda_or_die()` existed in `main.py` for an unknown amount of time
with a comment reading "call this during startup before spinning workers"
and was never actually called anywhere -- confirmed dead code, found while
investigating the 2026-08-26 TTS outage. A test asserting only that the
function itself raises correctly (the arithmetic) would not have caught
that it was never wired in (the lifecycle) -- see
`feedback_test_the_lifecycle_not_just_the_arithmetic` in project memory.
This file exercises the real `startup()` coroutine, not a reimplementation
of its logic.

Heavy/network dependencies are stubbed rather than skipped: `torch` is not
installed in the general dev venv (this service's own container image
installs a CUDA build), and `OrionBusAsync.connect()` is a real network
call. Both are faked so this test exercises real wiring with no network and
no GPU.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]


def _load_main_module(monkeypatch: pytest.MonkeyPatch, *, cuda_available: bool):
    """Stubs torch (controllable cuda.is_available) the same way
    test_stt_engine.py already does for this service, then loads app.main
    fresh via importlib so each test gets an independent module object --
    module-level globals (bus, *_task) must not leak between tests.
    """
    fake_torch = MagicMock()
    fake_torch.version.cuda = "12.6"
    fake_torch.backends.cuda.is_built.return_value = True
    fake_torch.cuda.is_available.return_value = cuda_available
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    # stt.py imports `whisper` at module level (tts.py's TTS import is lazy,
    # inside CoquiBackend.__init__, so no stub needed for that one) -- same
    # stub test_stt_engine.py already uses for this exact reason.
    monkeypatch.setitem(sys.modules, "whisper", MagicMock())
    for mod_name in ("app.main", "app.tts_worker", "app.stt_worker", "app"):
        sys.modules.pop(mod_name, None)

    spec = importlib.util.spec_from_file_location(
        "app.main", SERVICE_ROOT / "app" / "main.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["app.main"] = module
    spec.loader.exec_module(module)
    # The bus heartbeat opens its own Redis connection (HeartbeatOnly); keep it
    # off the network here. Its own lifecycle is covered by test_heartbeat_chassis.py.
    monkeypatch.setattr(module, "build_heartbeat_chassis", lambda: AsyncMock())
    return module, fake_torch


def _fake_bus_cls():
    """A stand-in OrionBusAsync: connect()/close() are no-ops, nothing
    touches a real Redis."""
    instance = MagicMock()
    instance.connect = AsyncMock()
    instance.close = AsyncMock()
    instance.redis = None
    cls = MagicMock(return_value=instance)
    return cls, instance


@pytest.fixture(autouse=True)
def _cleanup_sys_modules():
    yield
    for mod_name in ("app.main",):
        sys.modules.pop(mod_name, None)


def test_startup_logs_critical_but_does_not_raise_when_cuda_unavailable(monkeypatch, caplog):
    """Review finding, 2026-08-26: an earlier version of this patch let this
    raise and crash the WHOLE process -- bus, listener_task, stt_task, all
    of it -- before any of them started. STT does not need CUDA at all
    (stt.py falls back to CPU); the incident this patch closes is that STT
    SURVIVED a CUDA staleness event that killed TTS. A hard crash-at-boot
    took away exactly that resilience. The boot guard must log loud and let
    startup continue -- enforcement is the watchdog's job alone."""
    import logging

    module, _ = _load_main_module(monkeypatch, cuda_available=False)
    module.settings.tts_use_gpu = True
    module.settings.cuda_watchdog_enabled = True
    bus_cls, bus_instance = _fake_bus_cls()
    monkeypatch.setattr(module, "OrionBusAsync", bus_cls)

    async def _hang(*a, **k):
        await asyncio.sleep(3600)

    monkeypatch.setattr(module, "listener_worker", _hang)
    monkeypatch.setattr(module, "stt_listener_worker", _hang)

    async def _run():
        with caplog.at_level(logging.CRITICAL, logger="orion-whisper-tts"):
            await module.startup()  # must NOT raise
        assert module.listener_task is not None and not module.listener_task.done()
        assert module.stt_task is not None and not module.stt_task.done()
        # The watchdog still starts -- it is the actual enforcement path,
        # and will restart the process once its own failure_threshold is
        # reached (covered by test_cuda_watchdog.py's loop tests).
        assert module.cuda_watchdog_task is not None
        await module.shutdown()

    asyncio.run(_run())
    assert any("cuda_unavailable_at_boot" in r.getMessage() for r in caplog.records)
    bus_instance.connect.assert_awaited_once()


def test_startup_succeeds_and_starts_watchdog_when_cuda_available(monkeypatch):
    module, fake_torch = _load_main_module(monkeypatch, cuda_available=True)
    module.settings.tts_use_gpu = True
    module.settings.cuda_watchdog_enabled = True
    bus_cls, bus_instance = _fake_bus_cls()
    monkeypatch.setattr(module, "OrionBusAsync", bus_cls)

    async def _hang(*a, **k):
        await asyncio.sleep(3600)

    monkeypatch.setattr(module, "listener_worker", _hang)
    monkeypatch.setattr(module, "stt_listener_worker", _hang)

    async def _run():
        await module.startup()
        assert module.cuda_watchdog_task is not None
        assert not module.cuda_watchdog_task.done()
        await module.shutdown()

    asyncio.run(_run())
    bus_instance.connect.assert_awaited_once()
    bus_instance.close.assert_awaited_once()


def test_startup_skips_both_gpu_checks_when_gpu_mode_is_off(monkeypatch):
    """A deliberate CPU-mode deployment (tts_use_gpu=False) must not be
    forced to have a GPU by either the boot-time guard or the watchdog --
    both are gated on the SAME flag."""
    module, _ = _load_main_module(monkeypatch, cuda_available=False)
    module.settings.tts_use_gpu = False
    bus_cls, bus_instance = _fake_bus_cls()
    monkeypatch.setattr(module, "OrionBusAsync", bus_cls)

    async def _hang(*a, **k):
        await asyncio.sleep(3600)

    monkeypatch.setattr(module, "listener_worker", _hang)
    monkeypatch.setattr(module, "stt_listener_worker", _hang)

    async def _run():
        await module.startup()  # must not raise
        assert module.cuda_watchdog_task is None
        await module.shutdown()

    asyncio.run(_run())


def test_health_endpoint_reports_cuda_state(monkeypatch):
    """Review finding, 2026-08-26: neither /health nor the heartbeat's bus
    publish reflected CUDA state before this -- an operator polling /health
    during the poll_sec*failure_threshold window before a restart would see
    'status: ok' the whole time. This is the fix, tested directly against
    the real FastAPI route function, not a reimplementation of it."""
    module, _ = _load_main_module(monkeypatch, cuda_available=False)
    monkeypatch.setattr(module, "gpu_opens_in_a_new_process", lambda: True)
    module.settings.tts_use_gpu = True
    module.settings.cuda_watchdog_enabled = True

    async def _run():
        resp = await module.health()
        return resp

    resp = asyncio.run(_run())
    import json

    body = json.loads(bytes(resp.body))
    assert body["cuda_available"] is False
    assert body["cuda_watchdog_enabled"] is True


def test_health_endpoint_omits_cuda_state_in_cpu_mode(monkeypatch):
    """A deliberate CPU-mode deployment should not report a misleading
    cuda_available=False as though it were a fault -- there is no GPU
    expected in the first place."""
    module, _ = _load_main_module(monkeypatch, cuda_available=False)
    module.settings.tts_use_gpu = False

    async def _run():
        return await module.health()

    resp = asyncio.run(_run())
    import json

    body = json.loads(bytes(resp.body))
    assert body["cuda_available"] is None
    assert body["cuda_watchdog_enabled"] is False


def test_watchdog_disabled_flag_suppresses_the_task_even_with_gpu_on(monkeypatch):
    """CUDA_WATCHDOG_ENABLED=false must be honored independently of
    tts_use_gpu -- an operator opting out of the watchdog specifically
    (e.g. while debugging) must not be overridden."""
    module, _ = _load_main_module(monkeypatch, cuda_available=True)
    module.settings.tts_use_gpu = True
    module.settings.cuda_watchdog_enabled = False
    bus_cls, bus_instance = _fake_bus_cls()
    monkeypatch.setattr(module, "OrionBusAsync", bus_cls)

    async def _hang(*a, **k):
        await asyncio.sleep(3600)

    monkeypatch.setattr(module, "listener_worker", _hang)
    monkeypatch.setattr(module, "stt_listener_worker", _hang)

    async def _run():
        await module.startup()
        assert module.cuda_watchdog_task is None
        await module.shutdown()

    asyncio.run(_run())


def _health_body(module) -> dict:
    import json

    return json.loads(bytes(asyncio.run(module.health()).body))


def test_gpu_lost_while_torch_still_says_true_is_seen(monkeypatch):
    """Issue #5345, the real fault: this process's torch said True for 42 hours
    after the container lost the GPU."""
    module, fake_torch = _load_main_module(monkeypatch, cuda_available=True)
    monkeypatch.setattr(module, "gpu_opens_in_a_new_process", lambda: False)
    module.settings.tts_use_gpu = True
    assert fake_torch.cuda.is_available() is True
    assert _health_body(module)["cuda_available"] is False


def test_startup_gives_the_watchdog_the_new_process_check(monkeypatch):
    """The watchdog that startup() really starts must fire on that same fault."""
    module, _ = _load_main_module(monkeypatch, cuda_available=True)
    module.settings.tts_use_gpu = True
    module.settings.cuda_watchdog_enabled = True
    monkeypatch.setattr(module.settings, "cuda_watchdog_poll_sec", 0.01)
    answers = [True]  # fine at boot, lost after
    monkeypatch.setattr(
        module, "gpu_opens_in_a_new_process", lambda: answers.pop() if answers else False
    )
    restarts = []
    monkeypatch.setattr(module, "restart_process", lambda: restarts.append(1))
    bus_cls, _bus = _fake_bus_cls()
    monkeypatch.setattr(module, "OrionBusAsync", bus_cls)

    async def _hang(*a, **k):
        await asyncio.sleep(3600)

    monkeypatch.setattr(module, "listener_worker", _hang)
    monkeypatch.setattr(module, "stt_listener_worker", _hang)

    async def _run():
        await module.startup()
        await asyncio.wait_for(module.cuda_watchdog_task, timeout=5.0)
        await module.shutdown()

    asyncio.run(_run())
    assert restarts == [1]
    assert module._heartbeat_details() == {"cuda_available": False}


def test_startup_without_a_gpu_never_restarts(monkeypatch):
    """The restart that follows a permanent loss must be the last one."""
    module, _ = _load_main_module(monkeypatch, cuda_available=False)
    module.settings.tts_use_gpu = True
    module.settings.cuda_watchdog_enabled = True
    monkeypatch.setattr(module.settings, "cuda_watchdog_poll_sec", 0.01)
    monkeypatch.setattr(module, "gpu_opens_in_a_new_process", lambda: False)
    restarts = []
    monkeypatch.setattr(module, "restart_process", lambda: restarts.append(1))
    bus_cls, _bus = _fake_bus_cls()
    monkeypatch.setattr(module, "OrionBusAsync", bus_cls)

    async def _hang(*a, **k):
        await asyncio.sleep(3600)

    monkeypatch.setattr(module, "listener_worker", _hang)
    monkeypatch.setattr(module, "stt_listener_worker", _hang)

    async def _run():
        await module.startup()
        await asyncio.sleep(0.5)
        assert not module.cuda_watchdog_task.done()
        await module.shutdown()

    asyncio.run(_run())
    assert restarts == []


def test_one_bad_probe_at_boot_does_not_turn_the_watchdog_off(monkeypatch):
    module, _ = _load_main_module(monkeypatch, cuda_available=True)
    answers = [True, False]
    monkeypatch.setattr(module, "gpu_opens_in_a_new_process", lambda: answers.pop())
    assert asyncio.run(module._gpu_worked_at_boot()) is True


def test_a_boot_check_that_cannot_run_trusts_torch(monkeypatch):
    def _no_tool():
        raise FileNotFoundError("nvidia-smi")

    for torch_says in (True, False):
        module, _ = _load_main_module(monkeypatch, cuda_available=torch_says)
        monkeypatch.setattr(module, "gpu_opens_in_a_new_process", _no_tool)
        assert asyncio.run(module._gpu_worked_at_boot()) is torch_says


def test_the_container_healthcheck_fails_when_the_gpu_is_lost(monkeypatch):
    """Runs the compose file's own pattern on the real /health bytes."""
    import re

    compose = (SERVICE_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    pattern = re.search(r"/health \| grep -q '(.+?)'", compose).group(1).replace('\\"', '"')
    module, _ = _load_main_module(monkeypatch, cuda_available=True)
    module.settings.tts_use_gpu = True
    for opens, healthy in ((True, True), (False, False)):
        monkeypatch.setattr(module, "gpu_opens_in_a_new_process", lambda o=opens: o)
        body = bytes(asyncio.run(module.health()).body).decode()
        assert (pattern in body) is healthy


def test_health_says_unknown_when_the_check_cannot_run(monkeypatch):
    module, _ = _load_main_module(monkeypatch, cuda_available=True)

    def _no_tool():
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(module, "gpu_opens_in_a_new_process", _no_tool)
    module.settings.tts_use_gpu = True
    assert _health_body(module)["cuda_available"] is None


def test_torch_false_counts_even_when_nvidia_smi_is_missing(monkeypatch):
    """No tool to ask with is not a reason to ignore torch's own "no"."""
    module, _ = _load_main_module(monkeypatch, cuda_available=False)

    def _no_tool():
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(module, "gpu_opens_in_a_new_process", _no_tool)
    assert module._gpu_usable() is False


def test_startup_loads_both_models_without_waiting_for_them(monkeypatch):
    """The voice used to load on the first request: 100 s of one reply on 2026-12-23."""
    module, _ = _load_main_module(monkeypatch, cuda_available=True)
    module.settings.tts_use_gpu = False
    bus_cls, _bus = _fake_bus_cls()
    monkeypatch.setattr(module, "OrionBusAsync", bus_cls)
    loaded = []
    hold = asyncio.Event()

    async def _hang(*a, **k):
        await asyncio.sleep(3600)

    async def _stt():
        await hold.wait()
        loaded.append("stt")

    async def _tts():
        loaded.append("tts")

    monkeypatch.setattr(module, "listener_worker", _hang)
    monkeypatch.setattr(module, "stt_listener_worker", _hang)
    monkeypatch.setattr(module, "warm_stt", _stt)
    monkeypatch.setattr(module, "warm_tts", _tts)

    async def _run():
        await asyncio.wait_for(module.startup(), timeout=5)
        assert loaded == []
        hold.set()
        await asyncio.wait_for(module.warm_task, timeout=5)
        await module.shutdown()

    asyncio.run(_run())
    assert loaded == ["stt", "tts"]
