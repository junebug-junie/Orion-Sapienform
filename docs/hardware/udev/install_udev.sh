#!/bin/bash
# Run on Hermes: sudo /home/hermes/orion-body-uno/install_udev.sh
# Do not rely on $HOME under sudo (it becomes /root).
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RULE_SRC="$DIR/99-orion-body-ch340.rules"
if [[ ! -f "$RULE_SRC" ]]; then
  echo "missing rule file: $RULE_SRC" >&2
  exit 1
fi
install -m 644 "$RULE_SRC" /etc/udev/rules.d/99-orion-body-ch340.rules
udevadm control --reload-rules
udevadm trigger
echo "installed:"
ls -la /etc/udev/rules.d/99-orion-body-ch340.rules
