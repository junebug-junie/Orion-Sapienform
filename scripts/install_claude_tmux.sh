#!/usr/bin/env bash
# Install (or remove) the Claude-in-tmux shell functions for this user.
#   scripts/install_claude_tmux.sh            # install or update
#   scripts/install_claude_tmux.sh --uninstall
# Writes a managed block into ~/.bashrc with the functions inlined (no path back into a
# checkout, so no worktree gets pinned), and the tmux config to ~/.config/orion/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
rc="${BASHRC:-$HOME/.bashrc}"
conf_dir="${XDG_CONFIG_HOME:-$HOME/.config}/orion"
begin="# >>> orion claude-tmux >>>"
end="# <<< orion claude-tmux <<<"

strip_block() {
  [ -f "$rc" ] || return 0
  awk -v b="$begin" -v e="$end" '$0==b{skip=1;next} $0==e{skip=0;next} !skip' "$rc" > "$rc.orion-tmp"
  mv "$rc.orion-tmp" "$rc"
}

if [ "${1:-}" = "--uninstall" ]; then
  strip_block
  rm -f "$conf_dir/claude-tmux.conf"
  echo "removed the claude-tmux block from $rc"
  exit 0
fi

command -v tmux >/dev/null || { echo "tmux is not installed" >&2; exit 1; }
[ -f "$rc" ] && cp "$rc" "$rc.orion-backup.$(date +%Y%m%d%H%M%S)"
strip_block
mkdir -p "$conf_dir"
cp "$here/claude_tmux.conf" "$conf_dir/claude-tmux.conf"
{
  echo "$begin"
  cat "$here/claude_tmux.bash"
  echo "$end"
} >> "$rc"
echo "installed: $rc (block), $conf_dir/claude-tmux.conf. New shells start claude inside tmux."
