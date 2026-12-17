#!/bin/bash

#!/bin/bash

# Run once, collect GPU stats, save to /mnt/telemetry/gpu_stats

OUTDIR="${GPU_STATS_OUTDIR:-/mnt/telemetry/gpu_stats}"
mkdir -p "$OUTDIR"

TIMESTAMP=$(date -Iseconds)
OUTFILE="$OUTDIR/${TIMESTAMP}.csv"
PROCS_OUTFILE="$OUTDIR/${TIMESTAMP}.procs.csv"

# Read first, write after. nvidia-smi prints its errors on stdout, so piping it straight into the
# CSV once stored "Failed to initialize NVML: Unknown Error" as a card, 4530 times (issue #5345).
# A failed read exits 1 and writes no CSV: the caller records no reading, never a fake or old one.
# A host with no nvidia-smi has no cards to read: header only, exit 0.
# `timeout`: a wedged driver can hang nvidia-smi for good.
smi() { timeout -k 2 20 nvidia-smi "$@" --format=csv,noheader,nounits; }

rows=""
if command -v nvidia-smi >/dev/null 2>&1; then
    if ! rows=$(smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu,power.limit); then
        echo "nvidia-smi failed: ${rows:-no output}" >&2
        exit 1
    fi
    # All or nothing: one unreadable card must not leave a total that looks complete.
    if [ -z "$rows" ] || grep -qvE '^ *[0-9]+ *, *GPU-' <<< "$rows"; then
        echo "nvidia-smi gave something that is not a card list: ${rows:-no output}" >&2
        exit 1
    fi
fi

# temperature_gpu_c is the LAST column on purpose: readers that predate it (csv.DictReader by
# header name) are unaffected. Added for orion-hardware-watch's GPU heat rule (2026-09-29).
# power_limit_watts comes after it for the same reason: the card's enforced limit, so the cap held by
# orion-gpu-power-limits (config/gpu_power_limits.json) can be checked next to the draw (2026-10-29).
echo "timestamp,gpu_index,gpu_uuid,gpu_name,utilization_gpu,memory_used_mb,memory_total_mb,power_draw_watts,temperature_gpu_c,power_limit_watts" > "$OUTFILE"

if [ -n "$rows" ]; then
    while IFS=',' read -r index uuid name util mem_used mem_total power temp limit; do
        echo "$TIMESTAMP,$index,$uuid,$name,$util,$mem_used,$mem_total,$power,$temp,$limit" >> "$OUTFILE"
    done <<< "$rows"
fi

# Per-GPU compute-process list, joined back to the row above by gpu_uuid (not
# index -- --query-compute-apps does not report an index on every driver
# version, only gpu_uuid). Sibling filename deliberately does NOT end in a
# bare ".csv" pattern that the main-file glob in utils.py:collect_gpu_stats()
# would also match -- it's filtered out there explicitly by suffix, but the
# ".procs.csv" naming keeps that filter legible rather than relying on it alone.
echo "gpu_uuid,pid,process_name,used_memory_mb" > "$PROCS_OUTFILE"

# The process list is extra. If it fails, keep the card reading and list no processes.
if [ -n "$rows" ] && procs=$(smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory) && [ -n "$procs" ]; then
    while IFS=',' read -r gpu_uuid pid process_name used_memory; do
        echo "$gpu_uuid,$pid,$process_name,$used_memory" >> "$PROCS_OUTFILE"
    done <<< "$procs"
fi
exit 0
