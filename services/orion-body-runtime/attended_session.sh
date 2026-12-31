#!/usr/bin/env bash
# One operator command for an Orion session at the car (body car Phase 6). Hermes only.
#
#   ./attended_session.sh --i-am-present --minutes 15 --moves 10
#       Arm a session. Then move the RC sticks once and let go: that is the RC proof.
#       The session goes live when the daemon sees it (60 s limit). Orion may then ask
#       for one small move at a time. RC always wins.
#   ./attended_session.sh --label moved|not_moved|wheels_up|confounder:<word>
#       Label the next RC drive or nudge (one drive only). A label not used within 120 s is dropped.
#   ./attended_session.sh --end
#       End the session now.
#
# The daemon owns the serial port and the lease; this only talks to its control socket.
set -euo pipefail

if [[ "$*" != *"--i-am-present"* && "$*" != *"--end"* && "$*" != *"--label"* ]]; then
  echo "refusing: pass --i-am-present to arm, or --end, or --label <word>" >&2
  exit 2
fi

exec docker exec -e "ORION_BODY_OPERATOR=${ORION_BODY_OPERATOR:-${USER:-unknown}}" \
  orion-orion-body-runtime python -m app.cli session "$@"
