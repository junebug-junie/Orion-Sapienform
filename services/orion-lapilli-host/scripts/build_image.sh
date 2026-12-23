#!/usr/bin/env bash
# Build orion-lapilli-host:255981e on hecate from Lapilli's own Dockerfile at the pinned commit.
# Needs no GPU, so the deep thinker can stay up: compiling is held to CPU socket 0 (vLLM is on socket 1)
# and to 24 jobs (the Dockerfile's own -j"$(nproc)" would start 80).
#   build_image.sh [source directory]   default ~/lapilli-build/src; fetched there if missing
set -euo pipefail
COMMIT=255981ea2cf9c26de3d3bc549ab3f07a23f31303
src="${1:-$HOME/lapilli-build/src}"
if [[ ! -f "$src/Dockerfile" ]]; then
  git init -q "$src"
  git -C "$src" fetch -q --depth 1 https://github.com/chris83-dev/lapilli-v100 "$COMMIT"
  git -C "$src" checkout -q FETCH_HEAD
fi
pinned="$(mktemp)"
trap 'rm -f "$pinned"' EXIT
sed 's/&& cmake --build build -j"$(nproc)"/\&\& taskset -c 0-19,40-59 cmake --build build -j24/' "$src/Dockerfile" > "$pinned"
grep -q 'taskset -c 0-19,40-59 cmake --build build -j24' "$pinned" || {
  echo "Lapilli's Dockerfile changed: the compile limit did not apply." >&2; exit 1;
}
# qwen4exp is the only model family Tinfield needs; no SPEECH_CPP leaves the voice out.
docker build --progress=plain -f "$pinned" --build-arg BASALT_MODELS=qwen4exp --build-arg SPEECH_CPP= \
  -t orion-lapilli-host:255981e "$src"
