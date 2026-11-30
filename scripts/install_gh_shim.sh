#!/bin/sh
# One-time, idempotent: move the real gh to ~/.local/bin/gh.real, install scripts/gh_shim.sh as gh,
# and copy the token script beside the app key (so pruning a worktree cannot break gh).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="${ORION_GH_SHIM_BIN:-$HOME/.local/bin}"
APPDIR="${ORION_GITHUB_APP_DIR:-$HOME/.orion/github-app}"
if [ ! -e "$BIN/gh.real" ]; then
  [ -e "$BIN/gh" ] && head -c 4 "$BIN/gh" | grep -q ELF || { echo "no real gh binary at $BIN/gh" >&2; exit 1; }
  mv "$BIN/gh" "$BIN/gh.real"
fi
mkdir -p "$APPDIR"; cp "$DIR/github_app_bot.py" "$APPDIR/github_app_bot.py"
cp "$DIR/gh_shim.sh" "$BIN/gh.new"; chmod +x "$BIN/gh.new"; mv "$BIN/gh.new" "$BIN/gh"
echo "installed $BIN/gh (real gh: $BIN/gh.real)"
