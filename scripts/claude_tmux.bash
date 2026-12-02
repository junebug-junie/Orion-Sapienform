# Orion: Claude Code sessions live inside tmux, so they outlive the SSH window and the
# Claude universe map (orion/dev_universe) can open them in a browser tab.
# Installed into ~/.bashrc by scripts/install_claude_tmux.sh (managed block, --uninstall removes it).
# Escape hatch: CLAUDE_NO_TMUX=1 claude ...  or  command claude ...

__orion_cc_conf="${XDG_CONFIG_HOME:-$HOME/.config}/orion/claude-tmux.conf"
__orion_cc_map="${ORION_CLAUDE_MAP_URL:-http://100.92.216.81:8790/}"

# One tmux server per Claude session (socket cc-<name>): the session keeps this shell's
# exact environment, and no session can see another's.
__orion_cc_should_wrap() {
  [ -n "$CLAUDE_NO_TMUX" ] && return 1
  [ -n "$TMUX" ] && return 1
  [ -t 0 ] && [ -t 1 ] || return 1
  command -v tmux >/dev/null 2>&1 || return 1
  local a
  for a in "$@"; do
    case "$a" in -p|--print|-v|--version|-h|--help|--bg|--background) return 1 ;; esac
  done
  # Wrap only an interactive start: no arguments, flags first, or a prompt (it has a space).
  # A bare first word is a subcommand (mcp, update, agents, ...): those run directly, so a
  # new subcommand can never have its output swallowed by tmux.
  if [ $# -gt 0 ] && [[ "$1" != -* ]] && [[ "$1" != *" "* ]]; then
    return 1
  fi
  return 0
}

__orion_cc_name() {
  local base slug
  base=$(basename "$PWD")
  slug=${base#Orion-Sapienform-}
  [ "$base" = "Orion-Sapienform" ] && slug=main
  slug=$(printf '%s' "$slug" | tr -c 'A-Za-z0-9_-' '-' | cut -c1-40)
  printf 'cc-%s-%04x' "$slug" $(( ((RANDOM << 15) | RANDOM) & 0xffff ))
}

claude() {
  if ! __orion_cc_should_wrap "$@"; then
    command claude "$@"
    return
  fi
  local name conf_args=() tries=0
  name=$(__orion_cc_name)
  while tmux -L "$name" has-session 2>/dev/null && [ $tries -lt 5 ]; do
    name=$(__orion_cc_name)
    tries=$((tries + 1))
  done
  [ -f "$__orion_cc_conf" ] && conf_args=(-f "$__orion_cc_conf")
  tmux -L "$name" "${conf_args[@]}" new-session -s "$name" -c "$PWD" -- claude "$@"
}

# Sessions still running whose window is gone (no client attached).
__orion_cc_detached() {
  local dir sock name
  dir="${TMUX_TMPDIR:-/tmp}/tmux-$(id -u)"
  for sock in "$dir"/cc-*; do
    [ -S "$sock" ] || continue
    name=$(basename "$sock")
    # A wedged tmux server must not stall every SSH login: one second each, at most.
    timeout 1 tmux -L "$name" has-session 2>/dev/null || continue
    [ "$(timeout 1 tmux -L "$name" display-message -p '#{session_attached}' 2>/dev/null)" = "0" ] && printf '%s\n' "$name"
  done
}

claude-reopen() {
  local names=() n i pick
  while IFS= read -r n; do [ -n "$n" ] && names+=("$n"); done < <(__orion_cc_detached)
  if [ ${#names[@]} -eq 0 ]; then echo "No Claude sessions are waiting. Map: $__orion_cc_map"; return 0; fi
  for i in "${!names[@]}"; do
    printf '  %d) %s  (%s)\n' $((i + 1)) "${names[$i]}" "$(timeout 1 tmux -L "${names[$i]}" display-message -p '#{pane_current_path}' 2>/dev/null)"
  done
  read -r -p "Open which one? " pick
  [[ "$pick" =~ ^[0-9]+$ ]] && [ "$pick" -ge 1 ] && [ "$pick" -le ${#names[@]} ] || return 0
  tmux -L "${names[$((pick - 1))]}" attach
}

# On SSH login, say once if sessions are waiting, and where to open them.
if [ -n "$SSH_CONNECTION" ] && [ -z "$TMUX" ] && [ -t 1 ]; then
  __orion_cc_waiting=$(__orion_cc_detached | wc -l)
  if [ "$__orion_cc_waiting" -gt 0 ]; then
    echo "$__orion_cc_waiting Claude session(s) still running. Open from the map: $__orion_cc_map  (or type: claude-reopen)"
  fi
  unset __orion_cc_waiting
fi
