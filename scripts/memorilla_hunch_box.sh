#!/usr/bin/env bash
# Runs the hunch trial inside its own container. Every step but fetch: no network, one card, repo and models
# read-only. Run sheet: docs/runbooks/memorilla-hunch-trial.md.
#   MODELS=/mnt/models/hunch-trial scripts/memorilla_hunch_box.sh fetch
#   MODELS=/mnt/models/hunch-trial MEMORILLA=/path/to/clone GPU=0 scripts/memorilla_hunch_box.sh port-check
# GPU=none runs on the CPU. Private files stay in ~/.orion/hunch-trial. LIMIT is the hard time limit.
set -euo pipefail
image=orion-hunch-trial
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
home="${HUNCH_HOME:-$HOME/.orion/hunch-trial}"
cmd="${1:?which step: fetch, dry-run, port-check or run}"; shift
base=(--rm --init --user "$(id -u):$(id -g)")

if [ "$cmd" = fetch ]; then   # about 28.5 GB, each at a pinned revision
  : "${MODELS:?set MODELS to the folder for the models}"
  mkdir -p "$MODELS"
  get() {
    local name="$1" repo_id="$2" rev="$3"; shift 3
    timeout "${LIMIT:-4h}" docker run "${base[@]}" -e HF_HUB_OFFLINE=0 -v "$MODELS:/models" --entrypoint hf "$image" \
      download "$repo_id" --revision "$rev" --local-dir "/models/$name" "$@"
  }
  get Memorilla-Qwen3-8B memorilla/Memorilla-Qwen3-8B e872651195d62ca3326d913b8e2be68595d5a5f1 --include "pv4/*"
  get Memorilla-Data memorilla/Memorilla-Data 60349c65e7560f3ac3c1fd497401cdf96da850ba --repo-type dataset \
    --include "data/pv4/test-*" "embeddings/qwen3-embedding-4b/pv4/test/*"
  get bge-large-en-v1.5 BAAI/bge-large-en-v1.5 d4aa6901d3a41ba39fb536a557fa166f842b0e09 --exclude "onnx/*" "*.bin"
  get bge-reranker-v2-m3 BAAI/bge-reranker-v2-m3 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e
  get Qwen3-Embedding-4B Qwen/Qwen3-Embedding-4B 5cf2132abc99cad020ac570b19d031efec650f2b
  get Qwen3-8B Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218
  exit 0
fi

: "${MEMORILLA:?set MEMORILLA to the clone of snap-stanford/memorilla}"
mkdir -p "$home"; chmod 700 "$home"
args=("${base[@]}" --network none -v "$repo:/repo:ro" -v "$MEMORILLA:/memorilla:ro" -v "$home:/trial")
extra=(--memorilla /memorilla)
[ "${GPU:-0}" = none ] || args+=(--gpus "device=${GPU:-0}")
if [ "$cmd" != dry-run ]; then
  : "${MODELS:?set MODELS to the folder with the downloaded models}"
  args+=(-v "$MODELS:/models:ro"); extra+=(--models /models)
fi
exec timeout "${LIMIT:-2h}" docker run "${args[@]}" "$image" scripts/memorilla_hunch_trial.py --home /trial "$cmd" "${extra[@]}" "$@"
