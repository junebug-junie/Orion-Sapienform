#!/usr/bin/env bash
# Install (or update) the Claude universe map server and its control plane as systemd user
# units on athena (orion-dev-universe.service on :8790, orion-dev-universe-control.service
# on 127.0.0.1:8791).
#
#   orion/dev_universe/systemd/install.sh            # install, enable, start (or restart)
#   orion/dev_universe/systemd/install.sh --replace  # also stop a hand-started serve.py on the port first
#   orion/dev_universe/systemd/install.sh --check    # say what is installed and running; change nothing
#
# Run it from the primary main checkout (/mnt/scripts/Orion-Sapienform) after merge.
# It never runs sudo. Without linger, a user unit stops when the last login of the user
# ends; the script prints the one sudo command that keeps it running.
set -euo pipefail

REPO=/mnt/scripts/Orion-Sapienform
UNIT=orion-dev-universe.service
SRC="$(cd "$(dirname "$0")" && pwd)/$UNIT"
DEST="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$UNIT"
PORT=8790
CONTROL_UNIT=orion-dev-universe-control.service
CONTROL_SRC="$(cd "$(dirname "$0")" && pwd)/$CONTROL_UNIT"
CONTROL_DEST="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$CONTROL_UNIT"
HOST=100.92.216.81
mode=install
case "${1:-}" in
  --replace) mode=replace ;;
  --check) mode=check ;;
  "") ;;
  *) echo "usage: $0 [--replace|--check]" >&2; exit 2 ;;
esac

linger=$(loginctl show-user "$USER" -p Linger --value 2>/dev/null || echo unknown)
listener_pid() { ss -ltnpH "( sport = :$PORT )" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2; }

if [ "$mode" = check ]; then
  echo "unit file: $( [ -f "$DEST" ] && echo "$DEST" || echo 'not installed')"
  echo "unit state: $(systemctl --user is-active "$UNIT" 2>/dev/null || true)"
  echo "control unit file: $( [ -f "$CONTROL_DEST" ] && echo "$CONTROL_DEST" || echo 'not installed')"
  echo "control unit state: $(systemctl --user is-active "$CONTROL_UNIT" 2>/dev/null || true)"
  echo "linger for $USER: $linger"
  pid=$(listener_pid || true)
  echo "listening on :$PORT: ${pid:-nothing}$( [ -n "${pid:-}" ] && echo " ($(tr '\0' ' ' < /proc/"$pid"/cmdline 2>/dev/null))")"
  exit 0
fi

here=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$here" != "$REPO" ]; then
  echo "refusing: run this from the primary checkout $REPO (this copy is in $here). The unit runs that checkout's code." >&2
  exit 1
fi
if [ "$(git -C "$REPO" branch --show-current)" != main ]; then
  echo "refusing: $REPO is not on main." >&2
  exit 1
fi
if [ ! -x "$REPO/.venv/bin/python" ] || ! "$REPO/.venv/bin/python" -c 'import aiohttp' 2>/dev/null; then
  echo "refusing: $REPO/.venv/bin/python is missing or has no aiohttp." >&2
  exit 1
fi

pid=$(listener_pid || true)
if [ -n "${pid:-}" ] && ! systemctl --user show "$UNIT" -p MainPID --value 2>/dev/null | grep -qx "$pid"; then
  if [ "$mode" != replace ]; then
    echo "refusing: pid $pid already listens on :$PORT and is not this unit: $(tr '\0' ' ' < /proc/"$pid"/cmdline 2>/dev/null)" >&2
    echo "Run again with --replace to stop it and start the unit." >&2
    exit 1
  fi
  echo "stopping hand-started server pid $pid"
  kill "$pid"
  for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
fi

mkdir -p "$(dirname "$DEST")"
install -m 644 "$SRC" "$DEST"
install -m 644 "$CONTROL_SRC" "$CONTROL_DEST"
systemctl --user daemon-reload
systemctl --user enable "$UNIT" "$CONTROL_UNIT" >/dev/null
systemctl --user restart "$UNIT" "$CONTROL_UNIT"
sleep 3
systemctl --user --no-pager --lines=5 status "$UNIT" "$CONTROL_UNIT" || true
if [ "$linger" != yes ]; then
  echo
  echo "WARNING: linger is '$linger' for $USER, so this unit stops when $USER's last login session ends,"
  echo "and so does every session started with Resume (each runs in its own user scope)."
  echo "Juniper, run once:  sudo loginctl enable-linger $USER"
fi
