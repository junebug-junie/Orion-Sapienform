from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

from orion.schemas.telemetry.biometrics import BiometricsSummaryV1, BiometricsInductionV1, BiometricsInductionMetricV1
from orion.signals.normalization import clamp01, EwmaBand, InductionTracker
from orion.telemetry.cabinet_sensors import (
    CabinetPressureConfig,
    CabinetSensorTracker,
    compute_cabinet_pressures,
    extract_cabinet_measurements,
)
from orion.telemetry.ambient_audio import (
    AmbientAudioPressureConfig,
    AmbientAudioTracker,
    compute_ambient_audio_pressures,
    extract_ambient_audio_measurements,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def filter_temps(values: Iterable[float]) -> List[float]:
    cleaned: List[float] = []
    for v in values:
        if v in (-273.15, 65261.85):
            continue
        if v < -50 or v > 200:
            continue
        cleaned.append(v)
    return cleaned


@dataclass
class NormalizationConfig:
    thermal_min_c: float = 50.0
    thermal_max_c: float = 85.0
    disk_bw_mbps: float = 200.0
    net_bw_mbps: float = 125.0


def normalize_thermal(temp_c: Optional[float], cfg: NormalizationConfig) -> float:
    if temp_c is None:
        return 0.0
    span = cfg.thermal_max_c - cfg.thermal_min_c
    if span <= 0:
        return 0.0
    return clamp01((temp_c - cfg.thermal_min_c) / span)


def normalize_rate(rate: Optional[float], *, scale: float) -> float:
    if rate is None or scale <= 0:
        return 0.0
    return clamp01(rate / scale)


def _as_float(value: object) -> Optional[float]:
    """Strict: None for anything that is not a real, finite number.

    Booleans are rejected too -- `float(True)` is 1.0, which would enter a watt field as a
    perfectly plausible reading. nvidia-smi values arrive as space-padded strings
    (`" 58.08"`), so strings are parsed rather than refused.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if out != out or out in (float("inf"), float("-inf")):  # NaN / inf
        return None
    return out


def _sum_of(values: object) -> Optional[Tuple[float, int]]:
    """(sum, count) only if EVERY element parses. None if any element does not.

    All-or-nothing, deliberately. A partial sum is the absent-is-not-zero failure moved
    inside a key instead of between keys: on a 3-GPU box where one card reports `[N/A]`
    (nvidia-smi really does emit that), summing the survivors yields a number that is
    byte-identical to a genuine 2-GPU total and understates while looking complete. The
    caller pairs the sum with its count so a consumer can check it against the hardware.
    """
    if not isinstance(values, list) or not values:
        return None
    parsed = [_as_float(v) for v in values]
    if any(f is None for f in parsed):
        return None
    return sum(parsed), len(parsed)  # type: ignore[arg-type]


# BMC sensor names for motherboard parts: chipset/PCH and voltage regulators ("VR" as its
# own token, so it never matches inside another word). See board_temp_c_max below.
_BOARD_SENSOR_RE = re.compile(r"chipset|pch|(?<![a-z])vr(?![a-z])", re.IGNORECASE)


def board_temp_c_max(thermal_map: Any) -> Optional[float]:
    """Hottest chipset/VR sensor in a BMC `ilo_thermal_c` map, or None when none reports.

    Shared by a node's own summary (extract_measurements) and the cluster aggregator's BMC
    proxy (hecate's board is read by athena, so it never lands in hecate's own summary).
    """
    if not isinstance(thermal_map, dict):
        return None
    board = [
        t
        for name, t in ((str(k), _as_float(v)) for k, v in thermal_map.items())
        if t is not None and t > 0.0 and _BOARD_SENSOR_RE.search(name)
    ]
    return max(board) if board else None


# A container under this many busy cores is not published by name: its watts land in
# `container_cpu_watts_small` instead, so the split still sums to the whole. 0.05 cores is about
# 0.2 W at the fitted ~4.5 W per core, and it keeps ~100 idle containers out of every row.
CONTAINER_CPU_NAME_FLOOR_CORES = 0.05
CONTAINER_CPU_WATTS_PREFIX = "container_cpu_watts."


def container_cpu_measurements(sample: Dict[str, object], cpu_watts: Optional[float]) -> Dict[str, float]:
    """Each container's share of the CPU package watts ABOVE IDLE, in watts.

    THE MODEL (linear utilisation power model, Fan, Weber & Barroso 2007, "Power provisioning
    for a warehouse-sized computer"): package watts = idle + slope x busy cores. Fitted on this
    fleet's own history (scripts/analysis/fit_cpu_idle_watts.py, 2026-10-15..29, ~36.8k samples
    per host): athena 99 W + 4.5 W/core (R^2 0.91), circe 100 W + 4.8 W/core (R^2 0.86). So the
    watts a container causes are its share of busy cores times the watts above idle:

        container_w = (cpu_watts_total - idle) x container_cores / max(busy_cores, sum(container_cores))

    `cpu_watts_host_other` is the share no container holds (host processes, the kernel).
    `container_cpu_watts_small` sums containers under CONTAINER_CPU_NAME_FLOOR_CORES. The named
    containers + small + host_other = cpu_watts_total - idle (clamped at 0).

    Below the floor (circe at low load reads down to ~46 W against a 100 W intercept) the linear
    model does not hold: no split is published for that sample.

    The idle floor is a per-node setting (CPU_IDLE_WATTS_BY_NODE): the fit's intercept, not a
    reading. It is published as `cpu_idle_watts` beside the split so a reader sees the assumption.
    Absent when the package watts, the idle floor, the busy cores, or the container read is
    missing: never a split of a number that was not measured.
    """
    containers = sample.get("containers") if isinstance(sample.get("containers"), dict) else {}
    out: Dict[str, float] = {}
    busy = _as_float(containers.get("host_busy_cores"))
    if busy is None or busy < 0.0:
        return out
    out["cpu_busy_cores"] = busy
    idle = _as_float(containers.get("cpu_idle_watts"))
    cores = containers.get("cpu_cores")
    if cpu_watts is None or idle is None or idle < 0.0 or not isinstance(cores, dict):
        return out
    parsed = {str(k): v for k, v in ((k, _as_float(v)) for k, v in cores.items()) if v is not None and v >= 0.0}
    denom = max(busy, sum(parsed.values()))
    out["cpu_idle_watts"] = idle
    if cpu_watts < idle or denom <= 0.0:
        # Below the fitted floor (circe at low load, deep C-states: ~10% of its samples) the line
        # does not hold, so there is no honest split: absent, never a split of 0 W.
        return out
    above = cpu_watts - idle
    small = 0.0
    for name, c in parsed.items():
        w = above * c / denom
        if c >= CONTAINER_CPU_NAME_FLOOR_CORES:
            out[f"{CONTAINER_CPU_WATTS_PREFIX}{name}"] = w
        else:
            small += w
    out["container_cpu_watts_small"] = small
    out["cpu_watts_host_other"] = above * max(0.0, busy - sum(parsed.values())) / denom
    return out


def extract_measurements(sample: Dict[str, object]) -> Dict[str, float]:
    """Raw physical quantities from a biometrics sample, in their own units.

    ROADMAP B1. Everything else on BiometricsSummaryV1 is normalised to 0-1, which cannot be
    summed across hosts or compared over time. These are the numbers Juniper actually pays.

    THE INVARIANT: a key is absent when the quantity is not measured. Never 0.0, never a
    placeholder. circe has no reachable BMC, so writing `chassis_watts: 0.0` for it would
    make a fleet total silently understate by a whole machine while looking complete. Callers
    must use `.get(key)` and handle None, not `.get(key, 0.0)`.

    CONTAINMENT, and a consumer must not sum across it: `chassis_watts` is the whole-node
    draw measured at the PSU and ALREADY INCLUDES BOTH `gpu_watts_total` AND `cpu_watts_total`.
    Live on athena 2026-08-14: 407 W at the PSU, of which 210 W is the two CPU packages and
    44 W the GPU. So `chassis + cpu + gpu` reports 661 W for a 407 W machine -- a 62%
    over-count, and the error grows as the decomposition gets more complete.

    Use `chassis_watts` for what a node COSTS. Use the other two for what that cost is MADE OF:

        athena, 407 W at the wall
          210 W  cpu_watts_total   two packages, RAPL          52%
           44 W  gpu_watts_total   one P100, nvidia-smi        11%
          153 W  everything else   10 disks, RAM, fans, PSU    37%
                                   loss, NICs -- not measured

    That residual is a real unmeasured remainder, not a rounding error, and nothing in this
    dict claims to cover it. `gpu_watts_total` doubles as the only power figure available on a
    node with no reachable BMC (circe), where there is no `chassis_watts` to be contained by.

    DISK AND NETWORK BYTE RATES were withheld here until 2026-08-14 because both were wrong as
    *node-scale physical quantities*, which is what this dict claims to hold. Both collector
    bugs are now fixed and both quantities are published:

      - network read a network-namespaced /proc/net/dev from inside a bridged container, so it
        saw its own veth. Measured on athena: host 159,304 B/s vs container 1,357 B/s (117x);
        the day before, ~1000x. The ratio is unstable because these are different quantities,
        not a miscalibration. Fixed by reading the host namespace via /host_proc/1/net/dev and
        restricting to up physical NICs.
      - disk summed /proc/diskstats rows for whole disks AND their partitions, double-counting.
        Measured 19,378,995 vs 9,905,766 B/s over one window, a factor of 1.956 (1.97 the day
        before). Fixed by matching whole devices only.

    `net_bytes_per_sec` appears ONLY when the host namespace was actually readable
    (`network.scope == "host"`). A container-scoped reading is withheld entirely rather than
    published with a caveat, because absent-is-not-zero also means absent-is-not-approximately.
    """
    out: Dict[str, float] = {}

    def put(key: str, value: Optional[float]) -> None:
        if value is not None:
            out[key] = value

    ilo = sample.get("ilo") if isinstance(sample.get("ilo"), dict) else {}
    power = sample.get("power") if isinstance(sample.get("power"), dict) else {}
    gpu = sample.get("gpu") if isinstance(sample.get("gpu"), dict) else {}
    cpu = sample.get("cpu") if isinstance(sample.get("cpu"), dict) else {}
    temps = sample.get("temps") if isinstance(sample.get("temps"), dict) else {}

    # Chassis draw from the BMC. The dominant cost term, and the only one that composes
    # across hosts. Present on nodes with iLO configured; absent elsewhere.
    watts = _as_float(ilo.get("ilo_power_watts"))
    if watts is not None and watts >= 0.0:  # a negative draw is a sensor fault, not a reading
        out["chassis_watts"] = watts

    # Per-outlet PDU power, summed over this node's PSUs. Measured AT THE WALL rather than at
    # the machine's own PSU, so it is a genuinely independent instrument -- which is how iLO
    # got validated: atlas read 291 W on both at the same instant, 2026-08-15.
    #
    # NEVER SUMMED WITH `chassis_watts`. On a node with both (atlas) these are two meters on
    # THE SAME WATTS. `pdu_watts` is published separately so the pair stays comparable, and
    # `chassis_watts` keeps exactly one value per node.
    #
    # On a node with NO BMC (circe) the PDU is the only chassis measurement that exists, so it
    # fills `chassis_watts` -- but ONLY when iLO produced nothing. That ordering is deliberate:
    # it must never overwrite a BMC reading, because the two disagree instantaneously whenever
    # load is moving (iLO polls on a 60 s cadence, the PDU read is instantaneous -- measured
    # 737 W vs 484 W on atlas mid-burst) and whichever wrote last would win at random.
    pdu = sample.get("pdu") if isinstance(sample.get("pdu"), dict) else {}
    pdu_watts = _as_float(pdu.get("pdu_watts"))
    if pdu_watts is not None and pdu_watts >= 0.0:
        out["pdu_watts"] = pdu_watts
        if "chassis_watts" not in out:
            out["chassis_watts"] = pdu_watts

    # SUM, deliberately. `_power_pressure` takes the *mean* of the same list, which makes a
    # 3-GPU box normalise like a 1-GPU box -- fine for a self-relative band, wrong for a
    # fleet total. The two numbers are different quantities and both are kept.
    totals = _sum_of(power.get("gpu_power_watts"))
    if totals is None:
        # Fall back to the per-GPU entries when the flat list is absent or partial.
        gpus = gpu.get("gpus")
        if isinstance(gpus, list):
            totals = _sum_of([e.get("power_draw_watts") for e in gpus if isinstance(e, dict)])
    # An error next to the cards means some could not be read (gpu_host_stats.sh exit 3). The
    # per-card keys below stay true; a total of the rest would look complete, so there is none.
    if totals is not None and totals[0] >= 0.0 and not gpu.get("error"):
        out["gpu_watts_total"] = totals[0]
        out["gpu_count"] = float(totals[1])  # so a consumer can check the total against the box

    # GPU die temperature (nvidia-smi temperature.gpu, gpu_host_stats.sh's temperature_gpu_c column).
    # Per card as gpu{index}_temp_c so orion-hardware-watch's per-GPU heat rule reads indexed
    # history from orion_biometrics_summary, plus the hottest card. A card whose reading is
    # missing or not a number is omitted (absent-is-not-zero); a GPU with no usable index is
    # counted in the max but gets no per-card key.
    #
    # Per-card power and memory from the SAME nvidia-smi row (2026-10-29, act energy cost):
    #   gpu{index}_watts         power.draw. Per-act energy splits a card's watts above its idle
    #                            floor by GPU-pool lease share (orion/energy/act_energy.py); the
    #                            host total `gpu_watts_total` cannot say which card drew it.
    #   gpu{index}_mem_used_mb   memory.used, MiB as nvidia-smi reports it.
    #   gpu{index}_mem_total_mb  memory.total, MiB. With used: VRAM headroom per card.
    # Each key is independent and absent when its own column is missing or not a number.
    # NOT in FLEET_SUM_KEYS: a per-card key is already inside `gpu_watts_total`.
    gpus = gpu.get("gpus")
    if isinstance(gpus, list):
        hottest: Optional[float] = None
        for entry in gpus:
            if not isinstance(entry, dict):
                continue
            index = str(entry.get("gpu_index", "")).strip()
            if index.isdigit():
                card = int(index)
                for key, column in (("watts", "power_draw_watts"), ("mem_used_mb", "memory_used_mb"),
                                    ("mem_total_mb", "memory_total_mb")):
                    value = _as_float(entry.get(column))
                    if value is not None and value >= 0.0:
                        out[f"gpu{card}_{key}"] = value
            temp = _as_float(entry.get("temperature_gpu_c"))
            if temp is None or temp < 0.0:
                continue
            hottest = temp if hottest is None else max(hottest, temp)
            if index.isdigit():
                out[f"gpu{int(index)}_temp_c"] = temp
        if hottest is not None:
            out["gpu_temp_c_max"] = hottest

    # CPU package power from RAPL, summed over sockets. The largest previously-unattributed
    # term on athena: chassis 407 W, GPU 44 W, CPU 210 W across two packages -- more than half
    # the machine, invisible until now, on the node whose whole job is CPU orchestration.
    #
    # SAME CONTAINMENT RULE AS gpu_watts_total: this is already inside `chassis_watts`, which
    # is measured at the PSU. chassis + cpu + gpu is not a total, it is triple-counting. Use
    # `chassis_watts` for what a node costs and these two for what the cost is made of.
    cpu_watts = _as_float(power.get("cpu_package_watts"))
    if cpu_watts is not None and cpu_watts >= 0.0:
        out["cpu_watts_total"] = cpu_watts
    else:
        cpu_watts = None
    out.update(container_cpu_measurements(sample, cpu_watts))

    fan_map = ilo.get("ilo_fan_pct")
    if isinstance(fan_map, dict):
        fan_values = [f for f in (_as_float(v) for v in fan_map.values()) if f is not None]
        if fan_values:
            out["fan_pct_max"] = max(fan_values)

    # Motherboard heat: the hottest chipset or voltage-regulator sensor the BMC reports.
    # Not `temp_c_max` -- that is lm-sensors' hottest reading, which is the CPU package on
    # every node we run. The board's own parts (PCH/chipset, CPU/DIMM voltage regulators) are
    # only visible through the BMC. Names are vendor-specific, confirmed live 2026-10-09:
    # athena's HPE iLO says "22-Chipset", "16-VR P1", "18-VR P1 Mem 1"; circe's AMI BMC says
    # "PCH_TEMP", "VR_VCCIN_P0_TEMP", "VR_DIMMG0_TEMP". Absent when no such sensor reports.
    board_temp = board_temp_c_max(ilo.get("ilo_thermal_c"))
    if board_temp is not None:
        out["board_temp_c_max"] = board_temp

    put("temp_c_max", _as_float(temps.get("max_c")))
    put("cpu_cores", _as_float(cpu.get("cores")))
    loadavg = cpu.get("loadavg") if isinstance(cpu.get("loadavg"), dict) else {}
    put("load_1m", _as_float(loadavg.get("1m")))
    put("load_15m", _as_float(loadavg.get("15m")))

    # Disk throughput. Previously withheld because the collector summed whole disks AND their
    # partitions (measured 1.956x over-count on athena). Fixed in
    # BiometricsCollector._is_disk_device, so the number is now a real node-scale quantity and
    # is published rather than only surviving as a 0-1 band.
    disk = sample.get("disk") if isinstance(sample.get("disk"), dict) else {}
    disk_rate = _sum_of([disk.get("read_bytes_per_sec"), disk.get("write_bytes_per_sec")])
    if disk_rate is not None and disk_rate[0] >= 0.0:
        out["disk_bytes_per_sec"] = disk_rate[0]

    # Network throughput, and ONLY when it was read from the host namespace. A container-scoped
    # reading is this service's own veth traffic -- a different quantity, not a scaled one, so
    # it is withheld entirely rather than published with a caveat. That leaves the node absent
    # from the fleet total, which `measurements_missing` reports honestly; publishing 1,357 B/s
    # as a node's network load would not.
    network = sample.get("network") if isinstance(sample.get("network"), dict) else {}
    if network.get("scope") == "host":
        net_rate = _sum_of([network.get("rx_bytes_per_sec"), network.get("tx_bytes_per_sec")])
        if net_rate is not None and net_rate[0] >= 0.0:
            out["net_bytes_per_sec"] = net_rate[0]
        # Link capacity in Mb/s (bits), summed over up physical NICs. Kept alongside the rate
        # so a consumer can compute utilisation without re-deriving the denominator, and so
        # fleet uplink capacity is a fact rather than a config value repeated three times.
        put("net_link_mbps", _as_float(network.get("link_mbps")))
    return out


# How each raw measurement composes across the fleet. An explicit table, not a heuristic:
# guessing an aggregation from a key name is how you end up summing temperatures.
#
# EXTENSIVE -- adding a machine adds to the total.
FLEET_SUM_KEYS = (
    "chassis_watts",
    "gpu_watts_total",
    "cpu_watts_total",
    "pdu_watts",
    "gpu_count",
    "cpu_cores",
    "disk_bytes_per_sec",
    "net_bytes_per_sec",
    "net_link_mbps",
)
# INTENSIVE -- adding a machine cannot raise the fleet figure above its own hottest member.
FLEET_MAX_KEYS = ("temp_c_max", "fan_pct_max")
# DELIBERATELY NEITHER: load_1m / load_15m. A load average is relative to its own machine's
# core count (80 vs 96 vs 72 here), so summing is meaningless and taking a max compares
# incomparable scales. A fleet load figure would need per-core normalisation first, which is a
# different metric with its own justification -- so this omits it rather than inventing one.
# Any key not listed above is skipped for the same reason: unknown composition is not a licence
# to guess.


def aggregate_fleet_measurements(
    per_node: Dict[str, Optional[Dict[str, float]]],
) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    """Combine per-node raw measurements into fleet figures, carrying their coverage.

    ROADMAP B1's consumer. Returns (totals, missing) where `missing[k]` names the source nodes
    that did NOT report `k`.

    THE INVARIANT HAS TO SURVIVE AGGREGATION, which is the whole difficulty. Per-node,
    absent-is-not-zero is enforced by omitting the key. A naive `sum(...)` over nodes silently
    re-introduces exactly the error it was protecting against: circe has no reachable BMC, so a
    fleet `chassis_watts` computed from athena+atlas is a real number that is missing an entire
    machine, and nothing in the number itself says so.

    So a total is never returned alone. `missing` travels with it, and a consumer that reads
    `totals["chassis_watts"]` without checking `missing.get("chassis_watts")` is reading a
    partial sum as a complete one -- which is the same mistake, one level up.

    A node whose `measurements` is None (a producer predating the field) counts as missing for
    every key, not as a node with nothing to report.
    """
    totals: Dict[str, float] = {}
    missing: Dict[str, List[str]] = {}
    if not per_node:
        return totals, missing

    all_nodes = sorted(per_node)
    for key in (*FLEET_SUM_KEYS, *FLEET_MAX_KEYS):
        values: List[float] = []
        absent: List[str] = []
        for node in all_nodes:
            m = per_node.get(node)
            value = _as_float(m.get(key)) if isinstance(m, dict) else None
            if value is None:
                absent.append(node)
            else:
                values.append(value)
        if not values:
            continue  # nobody measured it: absent at the fleet level too, not zero
        totals[key] = sum(values) if key in FLEET_SUM_KEYS else max(values)
        if absent:
            missing[key] = absent
    return totals, missing


CONSTRAINTS = {
    "thermal": "THERMAL",
    "power": "POWER",
    "gpu_mem": "GPU_MEM",
    "gpu_util": "GPU_UTIL",
    "mem": "MEM",
    "disk": "DISK",
    "net": "NET",
    "containers": "CONTAINERS",
}


@dataclass
class PipelineConfig:
    thermal_min_c: float = 50.0
    thermal_max_c: float = 85.0
    disk_bw_mbps: float = 200.0
    net_bw_mbps: float = 125.0
    power_band_alpha: float = 0.1
    # Cabinet sensor node (Nano ESP32) config -- see orion/telemetry/cabinet_sensors.py.
    cabinet_climate_band_alpha: float = 0.1
    cabinet_particulate_band_alpha: float = 0.1
    cabinet_em_band_alpha: float = 0.1
    cabinet_uv_band_alpha: float = 0.1
    cabinet_vibration_band_alpha: float = 0.1
    cabinet_proximity_band_alpha: float = 0.1
    ambient_audio_rms_band_alpha: float = 0.1


class BiometricsPipeline:
    def __init__(self, cfg: PipelineConfig, *, window_sec: float = 30.0) -> None:
        self.cfg = cfg
        self.window_sec = window_sec
        self.power_band = EwmaBand(alpha=cfg.power_band_alpha)
        self.tracker = InductionTracker()
        self.cabinet_tracker = CabinetSensorTracker(
            CabinetPressureConfig(
                climate_band_alpha=cfg.cabinet_climate_band_alpha,
                particulate_band_alpha=cfg.cabinet_particulate_band_alpha,
                em_band_alpha=cfg.cabinet_em_band_alpha,
                uv_band_alpha=cfg.cabinet_uv_band_alpha,
                vibration_band_alpha=cfg.cabinet_vibration_band_alpha,
                proximity_band_alpha=cfg.cabinet_proximity_band_alpha,
            )
        )
        self.ambient_audio_tracker = AmbientAudioTracker(
            AmbientAudioPressureConfig(rms_band_alpha=cfg.ambient_audio_rms_band_alpha)
        )

    def update(self, sample: Dict[str, object]) -> Tuple[BiometricsSummaryV1, BiometricsInductionV1]:
        summary = self._summarize(sample)
        induction = self._induce(summary)
        stability = self._stability_from_induction(induction)
        summary.composites["stability"] = stability
        return summary, induction

    def _summarize(self, sample: Dict[str, object]) -> BiometricsSummaryV1:
        cpu = sample.get("cpu") or {}
        memory = sample.get("memory") or {}
        disk = sample.get("disk") or {}
        network = sample.get("network") or {}
        temps = sample.get("temps") or {}
        power = sample.get("power") or {}
        errors = sample.get("errors") or []

        cpu_util = float(cpu.get("util") or 0.0)
        loadavg = cpu.get("loadavg") or {}
        cores = max(int(cpu.get("cores") or 1), 1)
        load1 = float(loadavg.get("1m") or 0.0)
        cpu_pressure = clamp01(max(cpu_util, load1 / cores))

        gpu_util, gpu_mem = self._gpu_pressures(sample.get("gpu") or {})

        mem_total = memory.get("mem_total_kb") or 0
        mem_avail = memory.get("mem_available_kb") or 0
        mem_pressure = clamp01((mem_total - mem_avail) / mem_total) if mem_total else 0.0

        swap_total = memory.get("swap_total_kb") or 0
        swap_free = memory.get("swap_free_kb") or 0
        swap_pressure = clamp01((swap_total - swap_free) / swap_total) if swap_total else 0.0

        disk_rate = (disk.get("read_bytes_per_sec") or 0.0) + (disk.get("write_bytes_per_sec") or 0.0)
        disk_pressure = normalize_rate(disk_rate, scale=self.cfg.disk_bw_mbps * 1_000_000)

        net_rate = (network.get("rx_bytes_per_sec") or 0.0) + (network.get("tx_bytes_per_sec") or 0.0)
        # Prefer the link speed the kernel reports for this node's physical NICs over the
        # configured NET_BW_MBPS. `link_mbps` is Mb/s (bits); the scale here is bytes/sec, so
        # divide by 8. A wrong factor of 8 here would be invisible in a 0-1 band, which is
        # exactly the class of error that made this metric worthless in the first place.
        link_mbps = network.get("link_mbps")
        if isinstance(link_mbps, (int, float)) and not isinstance(link_mbps, bool) and link_mbps > 0:
            net_scale = float(link_mbps) * 1_000_000 / 8.0
        else:
            net_scale = self.cfg.net_bw_mbps * 1_000_000
        net_pressure = normalize_rate(net_rate, scale=net_scale)
        net_error_rate = float(network.get("error_rate") or 0.0)
        net_pressure = clamp01(max(net_pressure, net_error_rate))

        thermal_pressure = normalize_thermal(
            temps.get("max_c"),
            NormalizationConfig(
                thermal_min_c=self.cfg.thermal_min_c,
                thermal_max_c=self.cfg.thermal_max_c,
                disk_bw_mbps=self.cfg.disk_bw_mbps,
                net_bw_mbps=self.cfg.net_bw_mbps,
            ),
        )

        # `power` (via `_power_pressure`) was GPU-power-only (nvidia-smi power_draw_watts)
        # -- 0.0 on any node without an NVIDIA GPU, and even with one, blind to actual
        # whole-system draw (PSU, CPU, disks, fans). `ilo` (present only when this node
        # has iLO/BMC credentials configured, see app/ilo.py) carries a real chassis-level
        # PowerConsumedWatts reading -- strictly more complete, so prefer it over the
        # GPU-only estimate when available rather than trying to combine the two (they'd
        # otherwise double-count GPU draw, which is already a component of chassis watts).
        # Same adaptive EwmaBand as before, not a new fixed-max config -- per-node draw
        # baselines vary too much by hardware for one global max to make sense.
        ilo = sample.get("ilo") if isinstance(sample.get("ilo"), dict) else {}
        chassis_watts = ilo.get("ilo_power_watts")
        if isinstance(chassis_watts, (int, float)):
            self.power_band.update(float(chassis_watts))
            power_pressure = self.power_band.normalize(float(chassis_watts))
        else:
            power_pressure = self._power_pressure(power)

        # `disk_capacity` (how full a filesystem is, from
        # services/orion-biometrics/app/metrics.py::collect_disk_capacity) is
        # deliberately distinct from `disk` above (I/O throughput). Present only when
        # DISK_CAPACITY_MOUNTS is configured; a node with no mounts configured omits it.
        # Direct 0-100 -> 0-1 normalization, no adaptive band needed -- "percent full" is
        # already a bounded, meaningful scale on its own.
        disk_capacity_data = sample.get("disk_capacity") if isinstance(sample.get("disk_capacity"), dict) else {}
        disk_capacity_values = list((disk_capacity_data.get("disk_usage_pct") or {}).values())
        disk_capacity_pressure = clamp01(max(disk_capacity_values) / 100.0) if disk_capacity_values else 0.0

        # `fan` (RedFish fan speed, normalized to 0-100) -- present only when iLO is
        # configured and reports usable fan data. app/ilo.py fills this either from a
        # BMC-native "Percent" reading (athena's HPE iLO) or, as of 2026-09-08, from a
        # BMC-reported RPM value normalized against that same sensor's own vendor-declared
        # MinReadingRange/MaxReadingRange (circe's Gigabyte/AMI MegaRAC BMC) -- not always
        # a true vendor-native percent, but always percent-of-that-sensor's-own-rated-range.
        # Elevated fan speed is the BMC's own real-time thermal-stress response, not an
        # independent hazard signal on its own -- theory anchor: sustained high fan percent
        # indicates the chassis is actively compensating for thermal load, a legitimate
        # physical strain signal even though it is a *response to* (not sole cause of) that
        # load, similar to elevated heart rate under exertion.
        fan_values = list((ilo.get("ilo_fan_pct") or {}).values())
        fan_pressure = clamp01(max(fan_values) / 100.0) if fan_values else 0.0

        pressures = {
            "cpu": cpu_pressure,
            "gpu_util": gpu_util,
            "gpu_mem": gpu_mem,
            "mem": mem_pressure,
            "swap": swap_pressure,
            "disk": disk_pressure,
            "net": net_pressure,
            "thermal": thermal_pressure,
            "power": power_pressure,
            "disk_capacity": disk_capacity_pressure,
            "fan": fan_pressure,
        }

        headroom = {k: clamp01(1.0 - v) for k, v in pressures.items()}

        strain_inputs = [cpu_pressure, gpu_util, mem_pressure, disk_pressure, net_pressure, thermal_pressure, power_pressure]
        strain = sum(strain_inputs) / max(len(strain_inputs), 1)
        composites = {
            "strain": clamp01(strain),
            "homeostasis": clamp01(1.0 - strain),
            "stability": 0.0,
        }

        constraint = self._constraint_from_pressures(pressures)
        # peak_pressure/constraint are computed from `pressures` BEFORE the cabinet merge
        # below, deliberately: both already carry an explicit "binding constraint on this
        # HOST" meaning (see _peak_pressure's docstring and _constraint_from_pressures'
        # CONSTRAINTS map), neither of which any CONSTRAINTS entry names for the cabinet
        # channels. Folding cabinet_*_activity into that max would silently
        # change what `constraint`/`peak_pressure_channel` mean without updating either
        # function's own contract -- a real host thermal/power constraint should not lose
        # to a cabinet reading nothing has calibrated as comparably severe yet.
        peak_pressure, peak_pressure_channel = self._peak_pressure(pressures)
        telemetry_error_rate = clamp01(len(errors) / 5) if isinstance(errors, list) else 0.0

        measurements = extract_measurements(sample)
        # Cabinet sensor node (Nano ESP32): additive, same pattern as every other pressure
        # added to this pipeline (memory/thermal/disk/power/disk_capacity/fan) -- existing
        # host channels/composites/strain are untouched. UNLIKE those, a cabinet
        # measurement/pressure key is only added when a fresh frame is actually present
        # (see extract_cabinet_measurements/compute_cabinet_pressures docstrings): no Nano
        # attached means no cabinet_* keys at all, not a fabricated 0.0. That keeps a
        # never-yet-measured cabinet from reading as "measured, calm" downstream.
        cabinet_measurements = extract_cabinet_measurements(sample.get("sensors"))
        if cabinet_measurements:
            measurements.update(cabinet_measurements)
            pressures.update(compute_cabinet_pressures(cabinet_measurements, self.cabinet_tracker))
            headroom.update({k: clamp01(1.0 - v) for k, v in pressures.items() if k not in headroom})

        # Athena host ambient audio is additive cabinet context. Keep it after
        # peak_pressure/constraint, like the Nano cabinet channels above, so an
        # acoustic change cannot become the host's binding resource constraint.
        ambient_measurements = extract_ambient_audio_measurements(sample.get("ambient_audio"))
        if ambient_measurements:
            measurements.update(ambient_measurements)
            pressures.update(
                compute_ambient_audio_pressures(
                    ambient_measurements,
                    self.ambient_audio_tracker,
                )
            )
            headroom.update(
                {k: clamp01(1.0 - v) for k, v in pressures.items() if k not in headroom}
            )

        return BiometricsSummaryV1(
            peak_pressure=peak_pressure,
            peak_pressure_channel=peak_pressure_channel,
            timestamp=sample.get("timestamp"),
            node=sample.get("node"),
            service_name=sample.get("service_name"),
            service_version=sample.get("service_version"),
            pressures=pressures,
            headroom=headroom,
            composites=composites,
            constraint=constraint,
            telemetry_error_rate=telemetry_error_rate,
            measurements=measurements,
        )

    def _gpu_pressures(self, gpu: Dict[str, object]) -> Tuple[float, float]:
        gpus = gpu.get("gpus") if isinstance(gpu, dict) else None
        util_vals = []
        mem_vals = []
        if isinstance(gpus, list):
            for entry in gpus:
                if not isinstance(entry, dict):
                    continue
                util = entry.get("utilization_gpu")
                mem_used = entry.get("memory_used_mb")
                mem_total = entry.get("memory_total_mb")
                try:
                    if util is not None:
                        util_vals.append(float(util) / 100.0)
                except (TypeError, ValueError):
                    pass
                try:
                    if mem_used is not None and mem_total:
                        mem_vals.append(float(mem_used) / float(mem_total))
                except (TypeError, ValueError, ZeroDivisionError):
                    pass
        gpu_util = clamp01(sum(util_vals) / len(util_vals)) if util_vals else 0.0
        gpu_mem = clamp01(sum(mem_vals) / len(mem_vals)) if mem_vals else 0.0
        return gpu_util, gpu_mem

    def _power_pressure(self, power: Dict[str, object]) -> float:
        gpu_power = power.get("gpu_power_watts") if isinstance(power, dict) else None
        if not isinstance(gpu_power, list) or not gpu_power:
            return 0.0
        try:
            avg_power = sum(float(v) for v in gpu_power) / len(gpu_power)
        except (TypeError, ValueError):
            return 0.0
        self.power_band.update(avg_power)
        return self.power_band.normalize(avg_power)

    def _peak_pressure(self, pressures: Dict[str, float]) -> Tuple[Optional[float], Optional[str]]:
        """The binding constraint: the single highest pressure, and which channel it is.

        ADDED ALONGSIDE `strain`, which is deliberately left exactly as it is. `strain` is the
        MEAN of seven pressures, so a saturated channel is averaged away by its calm neighbours
        -- measured live 2026-08-14, athena's `power` at 1.000 with `strain` reading 0.443. It
        is also computed over only 7 of the 11 pressures, omitting `gpu_mem`, `swap`,
        `disk_capacity` and `fan`, which are the highest channel on two of three nodes.

        Both of those are real defects, and neither is fixed here, because `strain` is written
        straight into the field lattice's `cpu_pressure` channel
        (`services/orion-field-digester/app/ingest/state_deltas.py:125`, mode="replace") and
        feeds the substrate prediction-error diff. Changing its formula moves Orion's substrate.
        A new signal alongside it costs nothing and breaks nothing.

        THEORY ANCHOR, and why max rather than mean: this is Liebig's law of the minimum. A
        system saturates at whichever resource runs out first, so the binding constraint is the
        maximum pressure, and an average over non-binding resources is not a physical quantity.
        The mean answers "how loaded is this machine on average", which nothing actually needs;
        the max answers "what is about to stop it", which is the entire question this arc exists
        to ask.

        REUSE, checked before writing this: `_constraint_from_pressures` below already computes
        this same max. It then discards both halves of the answer -- the magnitude entirely, and
        the channel name unless it clears 0.7 AND appears in `CONSTRAINTS`. That map omits
        `swap`, `disk_capacity` and `fan`, so a peak in one of them reports "NONE" no matter how
        high. Live on athena 2026-08-15: `disk_capacity` at 0.772, over threshold, reported as
        `constraint=NONE`. That function is left untouched too -- `constraint` has its own
        consumers -- and this returns the numbers it throws away.

        Returns (None, None) for an empty pressure dict rather than 0.0: nothing measured is not
        the same as nothing under pressure, the same rule `measurements` follows.
        """
        if not pressures:
            return None, None
        channel, value = max(pressures.items(), key=lambda item: item[1])
        return clamp01(float(value)), channel

    def _constraint_from_pressures(self, pressures: Dict[str, float]) -> str:
        if not pressures:
            return "NONE"
        key, value = max(pressures.items(), key=lambda item: item[1])
        if value < 0.7:
            return "NONE"
        return CONSTRAINTS.get(key, "NONE")

    def _induce(self, summary: BiometricsSummaryV1) -> BiometricsInductionV1:
        metrics: Dict[str, BiometricsInductionMetricV1] = {}
        for name, value in summary.pressures.items():
            state = self.tracker.update(name, value)
            metrics[name] = BiometricsInductionMetricV1(
                level=state.level,
                trend=state.trend,
                volatility=clamp01(state.volatility),
                spike_rate=clamp01(state.spike_rate),
            )
        for name, value in summary.composites.items():
            state = self.tracker.update(name, value)
            metrics[name] = BiometricsInductionMetricV1(
                level=state.level,
                trend=state.trend,
                volatility=clamp01(state.volatility),
                spike_rate=clamp01(state.spike_rate),
            )
        return BiometricsInductionV1(
            timestamp=summary.timestamp,
            node=summary.node,
            service_name=summary.service_name,
            service_version=summary.service_version,
            window_sec=self.window_sec,
            metrics=metrics,
        )

    def _stability_from_induction(self, induction: BiometricsInductionV1) -> float:
        metric = induction.metrics.get("strain")
        if not metric:
            return 0.5
        return clamp01(1.0 - (0.5 * metric.volatility + 0.5 * metric.spike_rate))
