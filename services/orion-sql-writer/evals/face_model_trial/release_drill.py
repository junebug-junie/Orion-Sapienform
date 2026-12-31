#!/usr/bin/env python3
"""Drill: does AdaFace give its memory back on a REAL card when the host is about to refuse a detection?

The host's own scheduler, memory gate and AdaFace, on the first visible card. After the load, the floor is raised to just
above what is free, so the next task would be refused. Uses about 300 MB for a few seconds. Touches no live service.

    python3 release_drill.py <adaface dir>      (in the orion-vision-host image, with the repo mounted)
"""
import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[3] / "orion-vision-host"), str(HERE.parents[4])]


def main() -> int:
    import torch
    from app.adaface_shadow import AdafaceShadow
    from app.gpu import spare_above_gate_mb
    from app.scheduler import VisionScheduler

    torch.cuda.set_per_process_memory_fraction(500 * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    left = lambda: spare_above_gate_mb("cuda:0", 0, 0)  # noqa: E731
    shadow = AdafaceShadow(enabled=True, weights_path=sys.argv[1], spare_mb=lambda device: left())
    out = {"card": torch.cuda.get_device_name(0), "free_before_load": left(), "loaded": shadow.warm("cuda:0")}
    out["free_loaded"] = left()
    sched = VisionScheduler(devices=["cuda:0"], pick_metric="free_vram_mb", max_inflight=1, max_inflight_per_gpu=1,
                            queue_when_busy=False, max_queue=1, reserve_mb=0, soft_floor_mb=0, hard_floor_mb=left() + 60)

    async def task(pick):
        return pick.device

    out["without_release"] = asyncio.run(sched.submit(task))
    refused = sched.hard_floor_refusals_total
    sched.on_refusal = shadow.release
    out["with_release"] = asyncio.run(sched.submit(task))
    out |= {"free_released": left(), "refused_with_release": sched.hard_floor_refusals_total - refused,
            "releases": shadow.status()["releases"], "state": shadow.status()["state"]}
    ok = out["without_release"] == "cpu" and out["with_release"] == "cuda:0" and out["releases"] == 1
    print(json.dumps(out | {"passed": ok}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
