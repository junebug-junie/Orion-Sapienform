#!/usr/bin/env bash
# Install (or remove) the Claude-in-tmux shell functions for this user.
#   scripts/install_claude_tmux.sh            # install or update
#   scripts/install_claude_tmux.sh --uninstall
# Writes a managed block into ~/.bashrc with the functions inlined, and the tmux config
# to ~/.config/orion/. The block sets __orion_cc_repo to this checkout (parent of scripts/)
# so the resume list and the exit brief can import orion.dev_universe.session_brief.
# Re-run this script after pulling those changes, or after moving the checkout.
# A tmux server already running keeps the conf it loaded at start until that
# server is killed. athena is on tmux 3.4. This script refuses anything older,
# and it checks the source conf for #{window_name} before it edits ~/.bashrc.
# Backs up ~/.bashrc first, both ways. Writes in place, so a symlinked ~/.bashrc stays a
# symlink and keeps its mode. Refuses to touch a file whose markers do not pair up.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
rc="${BASHRC:-$HOME/.bashrc}"
conf_dir="${XDG_CONFIG_HOME:-$HOME/.config}/orion"
begin="# >>> orion claude-tmux >>>"
end="# <<< orion claude-tmux <<<"

backup() {
  [ -f "$rc" ] && cp -p "$rc" "$rc.orion-backup.$(date +%Y%m%d%H%M%S)" || true
}

strip_block() {
  [ -f "$rc" ] || return 0
  local nb ne tmp
  nb=$(grep -cxF -- "$begin" "$rc" || true)
  ne=$(grep -cxF -- "$end" "$rc" || true)
  if [ "$nb" != "$ne" ] || [ "$nb" -gt 1 ]; then
    echo "refusing to edit $rc: it has $nb start and $ne end markers for the orion claude-tmux block; fix it by hand" >&2
    exit 1
  fi
  [ "$nb" = 0 ] && return 0
  tmp=$(mktemp)
  awk -v b="$begin" -v e="$end" '$0==b{skip=1;next} $0==e{skip=0;next} !skip' "$rc" > "$tmp"
  cat "$tmp" > "$rc"
  rm -f "$tmp"
}

# tmux -V is "tmux 3.4", "tmux 3.3a", or "tmux next-3.4". Compare major.minor only.
require_tmux_34() {
  local line raw major rest minor
  line=$(tmux -V 2>/dev/null || true)
  raw=${line#* }
  raw=${raw#next-}
  raw=${raw%%[[:space:]]*}
  major=${raw%%.*}
  rest=${raw#*.}
  minor=${rest%%[!0-9]*}
  if [[ ! "$major" =~ ^[0-9]+$ || ! "$minor" =~ ^[0-9]+$ ]]; then
    echo "claude-tmux: cannot parse tmux version (${line:-empty}); this wrap needs tmux 3.4 or newer. Refusing to install." >&2
    exit 1
  fi
  if [ "$major" -lt 3 ] || { [ "$major" -eq 3 ] && [ "$minor" -lt 4 ]; }; then
    echo "claude-tmux: tmux $raw is older than 3.4. athena is on tmux 3.4. Refusing to install." >&2
    exit 1
  fi
}

if [ "${1:-}" = "--uninstall" ]; then
  backup
  strip_block
  rm -f "$conf_dir/claude-tmux.conf" "$conf_dir/claude-tmux-hook.sh"
  echo "removed the claude-tmux block from $rc"
  exit 0
fi

command -v tmux >/dev/null || { echo "tmux is not installed" >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 is not installed" >&2; exit 1; }
# Both checks run before backup and strip_block, so a bad source or an old
# tmux leaves ~/.bashrc and the installed conf untouched.
if ! grep -F -q '#{window_name}' "$here/claude_tmux.conf"; then
  echo "claude-tmux: source conf is missing #{window_name} ($here/claude_tmux.conf). Refusing to install." >&2
  exit 1
fi
require_tmux_34
backup
strip_block
mkdir -p "$conf_dir"
repo=$(cd "$here/.." && pwd)
# Placeholders, not sed: a checkout path may contain #, &, or backslashes.
# A new file renamed over the old one: every open session has a "track" process still reading
# this script, and bash would run whatever text landed at its old place in a rewritten file.
python3 -c '
import os, pathlib, sys
src, dest, hook, repo = sys.argv[1:5]
text = pathlib.Path(src).read_text()
text = text.replace("@HOOK@", hook).replace("@REPO@", repo)
new = pathlib.Path(dest + ".new")
new.write_text(text)
new.chmod(0o755)
os.replace(new, dest)
' "$here/claude_tmux_hook.sh" "$conf_dir/claude-tmux-hook.sh" "$conf_dir/claude-tmux-hook.sh" "$repo"
chmod 755 "$conf_dir/claude-tmux-hook.sh"
python3 -c '
import pathlib, sys
src, dest, hook = sys.argv[1:4]
text = pathlib.Path(src).read_text().replace("@HOOK@", hook)
pathlib.Path(dest).write_text(text)
' "$here/claude_tmux.conf" "$conf_dir/claude-tmux.conf" "$conf_dir/claude-tmux-hook.sh"
# A file without a final newline would glue the marker onto its last line.
if [ -s "$rc" ] && [ -n "$(tail -c1 "$rc")" ]; then
  echo >> "$rc"
fi
{
  echo "$begin"
  printf '__orion_cc_repo=%q\n' "$repo"
  cat "$here/claude_tmux.bash"
  echo "$end"
} >> "$rc"
echo "installed: $rc (block), $conf_dir/claude-tmux.conf. New shells start claude inside tmux."
echo "claude-tmux: a tmux server already running keeps the conf it loaded at start. Kill that server, or start a new session, after this install."
