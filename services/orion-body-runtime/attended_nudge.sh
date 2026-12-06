#!/usr/bin/env bash
# One operator command: stop listener, attended nudge, start listener.
# Hermes only. Requires --i-am-present among the nudge args.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

if [[ "$*" != *"--i-am-present"* ]]; then
  echo "refusing: pass --i-am-present (and other nudge flags) to this script" >&2
  exit 2
fi

docker compose -f docker-compose.yml stop orion-body-runtime
cleanup() {
  docker compose -f docker-compose.yml start orion-body-runtime || true
}
trap cleanup EXIT

export PYTHONPATH="${PYTHONPATH:-.}"
python3 -m app.cli nudge "$@"
