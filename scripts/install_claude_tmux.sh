#!/usr/bin/env bash
# Install (or remove) the Claude-in-tmux shell functions for this user.
#   scripts/install_claude_tmux.sh            # install or update
#   scripts/install_claude_tmux.sh --uninstall
# Writes a managed block into ~/.bashrc with the functions inlined (no path back into a
# checkout, so no worktree gets pinned), and the tmux config to ~/.config/orion/.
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

if [ "${1:-}" = "--uninstall" ]; then
  backup
  strip_block
  rm -f "$conf_dir/claude-tmux.conf" "$conf_dir/claude-tmux-hook.sh"
  echo "removed the claude-tmux block from $rc"
  exit 0
fi

command -v tmux >/dev/null || { echo "tmux is not installed" >&2; exit 1; }
backup
strip_block
mkdir -p "$conf_dir"
install -m 755 "$here/claude_tmux_hook.sh" "$conf_dir/claude-tmux-hook.sh"
sed "s#@HOOK@#$conf_dir/claude-tmux-hook.sh#g" "$here/claude_tmux.conf" > "$conf_dir/claude-tmux.conf"
# A file without a final newline would glue the marker onto its last line.
if [ -s "$rc" ] && [ -n "$(tail -c1 "$rc")" ]; then
  echo >> "$rc"
fi
{
  echo "$begin"
  cat "$here/claude_tmux.bash"
  echo "$end"
} >> "$rc"
echo "installed: $rc (block), $conf_dir/claude-tmux.conf. New shells start claude inside tmux."
