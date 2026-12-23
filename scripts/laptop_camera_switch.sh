#!/usr/bin/env bash
# One click: pause the laptop camera, click again to resume it.
#   laptop_camera_switch.sh            flip it
#   laptop_camera_switch.sh install    add the "Orion camera on/off" app icon
# The switch is a file; orion-vision-retina watches for it (RETINA_PAUSE_FILE).
# OFF is only said after the camera program itself reports that it let go.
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

health="${ORION_CAMERA_HEALTH_URL:-http://127.0.0.1:8027/health}"
status=0
if [[ -e "$dir/paused" ]]; then
  rm -- "$dir/paused"
  msg="Orion's camera is ON"
else
  : > "$dir/paused"
  msg="NOT CONFIRMED: Orion's camera may still be on. The camera program did not say it let go. To be sure: docker stop orion-vision-retina"
  status=1
  for _ in $(seq "${ORION_CAMERA_SWITCH_TRIES:-20}"); do
    if curl -fsS -m 2 "$health" 2>/dev/null | grep -Eq '"eye_state": ?"paused"'; then
      msg="Orion's camera is OFF. Click again to turn it back on."
      status=0
      break
    fi
    sleep 0.5
  done
fi
echo "$msg"
command -v notify-send >/dev/null && notify-send "$msg" || true
exit "$status"
