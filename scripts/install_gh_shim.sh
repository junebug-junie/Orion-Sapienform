#!/bin/sh
# One-time, idempotent: move the real gh to ~/.local/bin/gh.real, install scripts/gh_shim.sh as gh,
# and copy the token script beside the app key (so pruning a worktree cannot break gh).
#
# The shim is written IN PLACE (same inode) once it exists: Hub and harness-governor bind-mount
# ~/.local/bin/gh as a single file (/usr/local/bin/gh), and a single-file bind mount keeps pointing at
# the old inode when a file is replaced by rename. Containers started before the very first install
# still need a restart.
#
#   scripts/install_gh_shim.sh           install or update
#   scripts/install_gh_shim.sh --check   exit 1 when the installed shim or token script differs from the repo
#   scripts/install_gh_shim.sh --session-start
#                                        Claude Code SessionStart hook: one warning line on drift, else
#                                        silent; always exit 0; silent on a host with no shim installed.
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="${ORION_GH_SHIM_BIN:-$HOME/.local/bin}"
APPDIR="${ORION_GITHUB_APP_DIR:-$HOME/.orion/github-app}"
if [ "$1" = "--session-start" ]; then
  [ -e "$BIN/gh.real" ] || exit 0
  if ! sh "$0" --check >/dev/null 2>&1; then
    echo "gh shim DRIFT: the installed $BIN/gh or token script differs from this checkout. Run scripts/install_gh_shim.sh from the primary main checkout. ($(grep -m1 '^# orion-gh-shim:' "$BIN/gh" 2>/dev/null || echo 'no marker') installed)"
  fi
  exit 0
fi
if [ "$1" = "--check" ]; then
  rc=0
  for pair in "$DIR/gh_shim.sh:$BIN/gh" "$DIR/github_app_bot.py:$APPDIR/github_app_bot.py"; do
    src="${pair%%:*}"; dst="${pair#*:}"
    if cmp -s "$src" "$dst"; then echo "ok     $dst"; else echo "DRIFT  $dst differs from $src" >&2; rc=1; fi
  done
  echo "repo:      $(grep -m1 '^# orion-gh-shim:' "$DIR/gh_shim.sh" || echo none)"
  echo "installed: $(grep -m1 '^# orion-gh-shim:' "$BIN/gh" 2>/dev/null || echo none)"
  exit $rc
fi
if [ ! -e "$BIN/gh.real" ]; then
  [ -e "$BIN/gh" ] && head -c 4 "$BIN/gh" | grep -q ELF || { echo "no real gh binary at $BIN/gh" >&2; exit 1; }
  mv "$BIN/gh" "$BIN/gh.real"
fi
mkdir -p "$APPDIR"; cp "$DIR/github_app_bot.py" "$APPDIR/github_app_bot.py"
if [ -f "$BIN/gh" ]; then
  # Same inode, so bind mounts see the new text. Copy to a temp file first so the truncate-and-refill
  # window is one short local write. A gh call that starts inside that window can still misread the file.
  cp "$DIR/gh_shim.sh" "$BIN/gh.tmp.$$"; cat "$BIN/gh.tmp.$$" > "$BIN/gh"; rm -f "$BIN/gh.tmp.$$"
else
  cp "$DIR/gh_shim.sh" "$BIN/gh"
fi
chmod +x "$BIN/gh"
echo "installed $BIN/gh (real gh: $BIN/gh.real); $(grep -m1 '^# orion-gh-shim:' "$BIN/gh")"
