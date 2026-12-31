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
#
# The last line on stdout is the path of the CSV this run wrote. Read that file, never "the newest
# file": after a failed run the newest file is an old reading.
#   exit 0  every card was read
#   exit 3  PART of the cards were read: the CSV holds those, stderr says what was wrong. The good
#           cards are kept because their heat must stay watched; a total of them is not a total.
#   exit 1  nothing was read, nvidia-smi is missing, or the CSV could not be written. No path is printed.
#           A missing nvidia-smi is an error, not "no cards": every container that runs this asks for
#           the GPU with `runtime: nvidia`, which puts the tool there (Orion's review of PR #5353).
#
# 10 s each, so both reads end before the caller's own limit (SCRIPT_TIMEOUT_SEC in the biometrics
# service). That limit is the one that holds when nvidia-smi is stuck in the driver: `timeout`
# waits for a process that cannot be killed.
smi() { timeout -k 2 10 nvidia-smi "$@" --format=csv,noheader,nounits; }

# One printf to a temp file, then a rename: a full disk is an error, never a file with cards missing.
save() { printf '%s\n' "$2" > "$1.tmp" && mv -f "$1.tmp" "$1"; }

rows=""
problem=""
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi not found" >&2
    exit 1
fi
out=$(smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu,power.limit)
rc=$?
rows=$(grep -E '^ *[0-9]+ *, *GPU-' <<< "$out")
bad=$(grep -vE '^ *[0-9]+ *, *GPU-' <<< "$out" | grep -v '^ *$')
if [ "$rc" -ne 0 ] || [ -n "$bad" ] || [ -z "$rows" ]; then
    problem="nvidia-smi failed (exit $rc): ${bad:-no error text}"
    echo "$problem" >&2
    [ -n "$rows" ] || exit 1
fi

# temperature_gpu_c is the LAST column on purpose: readers that predate it (csv.DictReader by
# header name) are unaffected. Added for orion-hardware-watch's GPU heat rule (2026-09-29).
# power_limit_watts comes after it for the same reason: the card's enforced limit, so the cap held by
# orion-gpu-power-limits (config/gpu_power_limits.json) can be checked next to the draw (2026-10-29).
csv="timestamp,gpu_index,gpu_uuid,gpu_name,utilization_gpu,memory_used_mb,memory_total_mb,power_draw_watts,temperature_gpu_c,power_limit_watts"
if [ -n "$rows" ]; then
    while IFS=',' read -r index uuid name util mem_used mem_total power temp limit; do
        csv+=$'\n'"$TIMESTAMP,$index,$uuid,$name,$util,$mem_used,$mem_total,$power,$temp,$limit"
    done <<< "$rows"
fi
if ! save "$OUTFILE" "$csv"; then
    echo "could not write $OUTFILE" >&2
    exit 1
fi

# Per-GPU compute-process list, joined back to the row above by gpu_uuid (not
# index -- --query-compute-apps does not report an index on every driver
# version, only gpu_uuid). Sibling filename deliberately does NOT end in a
# bare ".csv", so no listing of the folder takes it for a card reading.
# The process list is extra. If it fails, keep the card reading and list no processes.
procs_csv="gpu_uuid,pid,process_name,used_memory_mb"
if [ -n "$rows" ] && procs=$(smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory) && [ -n "$procs" ]; then
    while IFS=',' read -r gpu_uuid pid process_name used_memory; do
        procs_csv+=$'\n'"$gpu_uuid,$pid,$process_name,$used_memory"
    done <<< "$procs"
fi
save "$PROCS_OUTFILE" "$procs_csv"

echo "$OUTFILE"
[ -z "$problem" ] || exit 3
exit 0
