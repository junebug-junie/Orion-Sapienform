#!/usr/bin/env bash
# One operator command: attended nudge through the running daemon.
# Hermes only. Requires --i-am-present among the nudge args.
# The daemon owns the serial port, so the listener no longer stops; the
# nudge is gated, sequenced, and its outcome is published to the bus.
set -euo pipefail

if [[ "$*" != *"--i-am-present"* ]]; then
  echo "refusing: pass --i-am-present (and other nudge flags) to this script" >&2
  exit 2
fi

exec docker exec -e "ORION_BODY_OPERATOR=${ORION_BODY_OPERATOR:-${USER:-unknown}}" \
  orion-orion-body-runtime python -m app.cli nudge "$@"
