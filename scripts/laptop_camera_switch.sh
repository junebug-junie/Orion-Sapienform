#!/usr/bin/env bash
# One click: pause the laptop camera, click again to resume it.
#   laptop_camera_switch.sh            flip it
#   laptop_camera_switch.sh install    add the "Orion camera on/off" app icon
# The switch is a file; orion-vision-retina watches for it (RETINA_PAUSE_FILE).
set -euo pipefail
dir="${ORION_CAMERA_SWITCH_DIR:-$HOME/.orion-camera}"
mkdir -p "$dir"

if [[ "${1:-}" == "install" ]]; then
  apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
  mkdir -p "$apps"
  cat > "$apps/orion-camera.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Orion camera on/off
Comment=Pause the camera for a video call; click again to resume
Exec="$(realpath "$0")"
Icon=camera-web
Terminal=false
DESKTOP
  echo "installed: $apps/orion-camera.desktop"
  exit 0
fi

if [[ -e "$dir/paused" ]]; then
  rm -- "$dir/paused"
  msg="Orion's camera is ON"
else
  : > "$dir/paused"
  msg="Orion's camera is OFF. Click again to turn it back on."
fi
echo "$msg"
command -v notify-send >/dev/null && notify-send "$msg" || true
