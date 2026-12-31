# services/orion-whisper-tts/app/main.py

import logging
import asyncio
import os
import uuid
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse
import torch

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_service_chassis import ChassisConfig, HeartbeatOnly

from .settings import settings
from .tts_worker import listener_worker, warm_tts
from .stt_worker import stt_listener_worker, warm_stt
from .cuda_watchdog import cuda_watchdog_loop, gpu_opens_in_a_new_process, restart_process

logging.basicConfig(
    level=logging.INFO,
    format="[WHISPER-TTS] %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger("orion-whisper-tts")

app = FastAPI(title="Orion Whisper/TTS Service")

# Global bus instance
bus: Optional[OrionBusAsync] = None
listener_task: Optional[asyncio.Task] = None
stt_task: Optional[asyncio.Task] = None
warm_task: Optional[asyncio.Task] = None
cuda_watchdog_task: Optional[asyncio.Task] = None
heartbeat_chassis: Optional[HeartbeatOnly] = None

# Identifies THIS process run. /health reports it and the bus heartbeat carries the
# same value (build_heartbeat_chassis), so both surfaces agree on restarts.
BOOT_ID = str(uuid.uuid4())

# The last answer of the watchdog's check; the bus heartbeat carries it. None = CPU
# mode, no check has finished yet, or the last check could not run.
last_gpu_check: Optional[bool] = None



def _require_cuda_or_die() -> None:
    if torch.version.cuda is None or not torch.backends.cuda.is_built():
        raise RuntimeError(
            f"FATAL: torch is not a CUDA build. torch={torch.__version__} torch.version.cuda={torch.version.cuda}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "FATAL: CUDA build detected but CUDA is not available at runtime. "
            f"torch.version.cuda={torch.version.cuda} "
            f"NVIDIA_VISIBLE_DEVICES={os.getenv('NVIDIA_VISIBLE_DEVICES')} "
            f"CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES')} "
            "Check container GPU passthrough (/dev/nvidia* should exist)."
        )

# call this during startup before spinning workers


def _gpu_usable() -> bool:
    """Both must hold. torch's answer in this process stays True after the
    container loses the GPU, so a new process is asked as well (issue #5345).
    torch is still asked because it can be False here while nvidia-smi works."""
    try:
        opens = gpu_opens_in_a_new_process()
    except Exception:
        # The check could not run (no nvidia-smi). A "no" from torch still counts.
        if not torch.cuda.is_available():
            return False
        raise
    return opens and bool(torch.cuda.is_available())


def _checked_gpu_usable() -> bool:
    global last_gpu_check
    try:
        last_gpu_check = _gpu_usable()
    except Exception:
        last_gpu_check = None
        raise
    return last_gpu_check


async def _gpu_worked_at_boot() -> bool:
    """Asked twice, because a "no" here means the watchdog will not restart."""
    for attempt in (1, 2):
        try:
            if await asyncio.to_thread(_checked_gpu_usable):
                return True
        except Exception as exc:
            # _gpu_usable raises only when torch says yes and nvidia-smi cannot run.
            logger.warning("boot_gpu_check_could_not_run error=%s", exc)
            return True
        if attempt == 1:
            await asyncio.sleep(1.0)
    return False


def _heartbeat_details() -> dict:
    return {"cuda_available": last_gpu_check}


def build_heartbeat_chassis() -> HeartbeatOnly:
    """Standard SystemHealthV1 heartbeat (orion:system:health) on its own bus
    connection, separate from `bus` (the TTS/STT listeners'). Replaces a
    hand-rolled 30s loop that reported the made-up node name "whisper-node".
    Pattern: docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md."""
    chassis = HeartbeatOnly(
        ChassisConfig(
            service_name=settings.service_name,
            service_version=settings.service_version,
            node_name=settings.node_name,
            bus_url=settings.orion_bus_url,
            bus_enabled=settings.orion_bus_enabled,
            heartbeat_interval_sec=settings.heartbeat_interval_sec,
        ),
        heartbeat_details=_heartbeat_details,
    )
    chassis.boot_id = BOOT_ID
    return chassis


async def _warm_models() -> None:
    """Whisper first: it is quick, and a voice message needs it first."""
    await warm_stt()
    await warm_tts()


@app.on_event("startup")
async def startup() -> None:
    global bus, listener_task, stt_task, warm_task, heartbeat_chassis, cuda_watchdog_task
    logger.info(
        "Starting Whisper/TTS service %s v%s",
        settings.service_name,
        settings.service_version,
    )
    logger.info(
        "TTS configured backend=%s model=%s gpu=%s language=%s default_speaker=%s default_speaker_wav=%s",
        settings.tts_backend,
        settings.tts_model_name,
        settings.tts_use_gpu,
        settings.tts_default_language,
        settings.tts_default_speaker or "(none)",
        settings.tts_default_speaker_wav or "(none)",
    )

    gpu_expected = settings.tts_use_gpu

    # Advisory ONLY -- logs loud, never raises. Review finding, 2026-08-26:
    # an earlier version of this patch let _require_cuda_or_die() raise here,
    # which crashed the ENTIRE process -- bus, listener_task, stt_task, all
    # of it -- before any of them started. STT (openai-whisper) does not
    # need CUDA at all (stt.py falls back to CPU); the whole point of the
    # incident this patch closes is that STT survived a CUDA staleness event
    # that killed TTS. A hard crash-at-boot took away exactly the resilience
    # this closes on. Boot with CUDA already broken must degrade the same
    # way a break mid-uptime does -- loud logs, bus/STT keep running -- not
    # worse.
    #
    # Enforcement (actually acting on a real GPU failure) is the
    # cuda_watchdog's job alone, below -- ONE mechanism for both "broken at
    # boot" and "broken mid-uptime" rather than two that can drift out of
    # sync. It restarts only a process that has had a working GPU, so a
    # boot-broken one stays up and serves STT instead of restarting forever.
    if gpu_expected:
        try:
            _require_cuda_or_die()
        except RuntimeError as exc:
            logger.critical("[WHISPER-TTS] cuda_unavailable_at_boot %s", exc)

    bus = OrionBusAsync(
        url=settings.orion_bus_url,
        enabled=settings.orion_bus_enabled,
    )
    await bus.connect()

    # Start the bus listener as an async task
    listener_task = asyncio.create_task(listener_worker(bus))
    stt_task = asyncio.create_task(stt_listener_worker(bus))
    # Not awaited: the listeners and /health answer while the models load.
    warm_task = asyncio.create_task(_warm_models())
    # A heartbeat failure is logged, never fatal: TTS/STT keep serving.
    try:
        chassis = build_heartbeat_chassis()
        await chassis.start_background()
        heartbeat_chassis = chassis
        logger.info(
            "system_health_heartbeat_started service=%s node=%s interval_sec=%s",
            settings.service_name,
            settings.node_name,
            settings.heartbeat_interval_sec,
        )
    except Exception as exc:
        logger.warning("system_health_heartbeat_start_failed error=%s", exc)
        heartbeat_chassis = None
    if gpu_expected and settings.cuda_watchdog_enabled:
        worked_at_start = await _gpu_worked_at_boot()
        cuda_watchdog_task = asyncio.create_task(
            cuda_watchdog_loop(
                poll_sec=settings.cuda_watchdog_poll_sec,
                failure_threshold=settings.cuda_watchdog_failure_threshold,
                is_cuda_available=_checked_gpu_usable,
                on_trigger=restart_process,
                worked_at_start=worked_at_start,
            )
        )


@app.on_event("shutdown")
async def shutdown() -> None:
    global bus, listener_task, stt_task, heartbeat_chassis, cuda_watchdog_task
    logger.info("Shutting down Whisper/TTS service...")

    # Review finding, 2026-08-26: these were four hand-copied cancel/await/
    # except blocks (three pre-dating this patch, one added by it) that
    # could drift independently -- a 5th background task added later means
    # another hand-applied copy, easy to apply to some sites and silently
    # miss one. One helper, applied uniformly to all four.
    if heartbeat_chassis is not None:
        try:
            await heartbeat_chassis.stop()
        except Exception as exc:
            logger.warning("system_health_heartbeat_stop_error error=%s", exc)
        heartbeat_chassis = None

    for task in (listener_task, stt_task, warm_task, cuda_watchdog_task):
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    if bus:
        await bus.close()


@app.get("/health")
async def health():
    # Review finding, 2026-08-26: neither /health nor the heartbeat's own
    # bus publish reflected CUDA state at all -- for the full poll_sec *
    # failure_threshold window before a restart, both kept reporting
    # "status: ok" while the watchdog was silently counting toward one.
    # A fresh, direct read here (not the watchdog's own internal counter,
    # which stays private to that loop) gives an operator or monitor
    # polling /health real-time visibility without waiting on a log line.
    # In a thread: it starts a process. null = CPU mode, or the check itself
    # could not run; never a guess.
    cuda_status = None
    if settings.tts_use_gpu:
        try:
            cuda_status = await asyncio.to_thread(_gpu_usable)
        except Exception as exc:
            logger.warning("health_gpu_check_could_not_run error=%s", exc)
    return JSONResponse(
        {
            # The container healthcheck reads this. HTTP stays 200: the process
            # still serves speech-to-text.
            "status": "degraded" if cuda_status is False else "ok",
            "service": settings.service_name,
            "version": settings.service_version,
            "boot_id": BOOT_ID,
            "bus": "connected" if (bus and bus.redis) else "disconnected",
            "cuda_available": cuda_status,
            "cuda_watchdog_enabled": bool(
                settings.tts_use_gpu and settings.cuda_watchdog_enabled
            ),
        }
    )
