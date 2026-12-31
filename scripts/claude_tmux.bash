# Orion: Claude Code sessions live inside tmux, so they outlive the SSH window and the
# Claude universe map (orion/dev_universe) can open them in a browser tab.
# Installed into ~/.bashrc by scripts/install_claude_tmux.sh (managed block, --uninstall removes it).
# Escape hatch: CLAUDE_NO_TMUX=1 claude ...  or  command claude ...

__orion_cc_conf="${XDG_CONFIG_HOME:-$HOME/.config}/orion/claude-tmux.conf"
__orion_cc_map="${ORION_CLAUDE_MAP_URL:-http://100.92.216.81:8790/}"
__orion_cc_ended_dir="${ORION_CC_ENDED_DIR:-$HOME/.orion/dev-universe/ended}"
# Checkout that owns the session-brief helper. install_claude_tmux.sh sets this in ~/.bashrc,
# because the inlined copy has no path of its own. Sourcing this file from the repo uses its parent.
if [ -z "${__orion_cc_repo:-}" ]; then
  __orion_cc_src="${BASH_SOURCE[0]:-}"
  if [ -n "$__orion_cc_src" ]; then
    __orion_cc_repo=$(cd "$(dirname "$__orion_cc_src")/.." 2>/dev/null && pwd) || true
  fi
  unset __orion_cc_src
fi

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

# Copy src to dest with any resume= line removed. The row stays listable.
__orion_cc_write_without_resume() {
  local src="$1" dest="$2" tmp
  [ -f "$src" ] || return 0
  tmp="$dest.tmp.$$"
  grep -v '^resume=' "$src" > "$tmp" || true
  mv "$tmp" "$dest"
}

# A resume in another folder would let Claude work in a different checkout, so it is refused.
# The map's sessions table refuses for the same reason.
__orion_cc_folder_ok() {
  [ -n "$1" ] && [ -d "$1" ] && return 0
  echo "Not resumed: the folder ${1:-(not saved)} of this session no longer exists (the worktree was probably removed). Session id: $2"
  return 1
}

# r writes ended/<name>.resume and closes that tmux server.
# Whichever shell was blocked in `claude` or `claude-reopen` calls this when
# tmux returns. Both can wake up. A lock file that bash creates itself (set -C) lets
# only one shell resume. mkdir is no lock: the uutils mkdir in Ubuntu 26.04 lets two win.
# While it is held, mv claims .resume and/or the txt row. Resume is requested when
# .resume exists or the txt row says resume=1. Return 1, and do not start
# Claude, when resume was not requested, the session id is missing, or this
# shell lost the lock. Before Claude starts, the ended row is put back without
# resume=, so a failed resume stays listable. That Claude status can also be 1,
# so __orion_cc_did_resume=1 only after Claude was actually started.
# .briefed is removed once this shell claims the resume, so a later death of
# this name is not treated as the brief pane.
__orion_cc_consume_resume() {
  local name="$1" file resume_file sid cwd claim_txt claim_resume lock rc resume_line
  unset __orion_cc_did_resume __orion_cc_refused
  file="$__orion_cc_ended_dir/$name.txt"
  resume_file="$__orion_cc_ended_dir/$name.resume"
  claim_txt="$file.claim.$$"
  claim_resume="$resume_file.claim.$$"
  lock="$__orion_cc_ended_dir/$name.claim"
  if ! (set -C; : > "$lock") 2>/dev/null; then
    return 1
  fi
  resume_line=$(sed -n 's/^resume=//p' "$file" 2>/dev/null | head -1)
  sid=$(sed -n 's/^session=//p' "$file" 2>/dev/null | head -1)
  cwd=$(sed -n 's/^cwd=//p' "$file" 2>/dev/null | head -1)
  if { [ ! -f "$resume_file" ] && [ "$resume_line" != 1 ]; } || [ -z "$sid" ]; then
    rm -f "$lock"
    return 1
  fi
  if [ -f "$resume_file" ]; then
    mv "$resume_file" "$claim_resume" 2>/dev/null || true
  fi
  if [ -f "$file" ] && [ "$resume_line" = 1 ]; then
    mv "$file" "$claim_txt" 2>/dev/null || true
  fi
  tmux -L "$name" kill-server 2>/dev/null || true
  # Put the row back before Claude starts. Do not delete it: a failed resume
  # must stay in claude-reopen. Drop only the claim and the flag file.
  if [ -f "$claim_txt" ]; then
    __orion_cc_write_without_resume "$claim_txt" "$file"
  elif [ -f "$file" ]; then
    __orion_cc_write_without_resume "$file" "$file"
  fi
  rm -f "$claim_txt" "$claim_resume" "$resume_file" "$__orion_cc_ended_dir/$name.briefed"
  rm -f "$lock"
  __orion_cc_folder_ok "$cwd" "$sid" || { __orion_cc_refused=1; return 1; }
  (
    cd "$cwd" || exit 1
    claude --resume "$sid"
  )
  rc=$?
  __orion_cc_did_resume=1
  return "$rc"
}

# Say which session this shell just left, and the one line that gets back into it.
# The .txt row exists only once Claude itself has ended; before that the session still runs.
__orion_cc_say_left() {
  local name="$1" rc="${2:-0}" row sid cwd
  row="$__orion_cc_ended_dir/$name.txt"
  if [ ! -f "$row" ] && tmux -L "$name" has-session 2>/dev/null; then
    # A failed attach never went in, so there is nothing to say.
    [ "$rc" = 0 ] && printf 'Left %s (still running). Back in: cc %s\n' "$name" "$name"
    return 0
  fi
  [ -f "$row" ] || row="$__orion_cc_ended_dir/$name.live"
  sid=$(sed -n 's/^session=//p' "$row" 2>/dev/null | head -1)
  cwd=$(sed -n 's/^cwd=//p' "$row" 2>/dev/null | head -1)
  if [ -n "$sid" ] && [ -d "$cwd" ]; then
    printf 'Left %s (ended). Resume: cd %q && claude --resume %s\n' "$name" "$cwd" "$sid"
  elif [ -n "$sid" ]; then  # a resume line for another folder would open a different checkout
    printf 'Left %s (ended). No resume: its folder %s is gone. Session id: %s\n' "$name" "${cwd:-(not saved)}" "$sid"
  elif [ -f "$row" ] || [ "$rc" = 0 ]; then
    printf 'Left %s (ended).\n' "$name"
  fi  # else tmux never started: there was no session to leave
}

# Attach to a running session. When it lets go: resume if r was pressed, else name it.
__orion_cc_attach() {
  local name="$1" attach_rc resume_rc
  tmux -L "$name" attach
  attach_rc=$?
  # r during this attach writes .resume, then the server dies and attach returns.
  __orion_cc_consume_resume "$name"
  resume_rc=$?
  if [ "${__orion_cc_did_resume:-}" = 1 ]; then
    unset __orion_cc_did_resume
    return "$resume_rc"
  fi
  __orion_cc_say_left "$name" "$attach_rc"
  [ "${__orion_cc_refused:-}" = 1 ] && return 1  # r was pressed and nothing was resumed
  return "$attach_rc"
}

# cc <bit of the name>: open that session. cc alone: the ones you typed in lately.
cc() {
  local dir="${TMUX_TMPDIR:-/tmp}/tmux-$(id -u)" s base matches=()
  if [ -z "${1:-}" ]; then
    echo "Usage: cc <bit of the session name>"
    [ -x "${__orion_cc_repo:-}/scripts/universe" ] && "$__orion_cc_repo/scripts/universe" touched
    return 1
  fi
  if [ -S "$dir/$1" ] && tmux -L "$1" has-session 2>/dev/null; then
    __orion_cc_attach "$1"
    return
  fi
  for s in "$dir"/cc-*"$1"*; do
    [ -S "$s" ] || continue
    base=$(basename "$s")
    tmux -L "$base" has-session 2>/dev/null && matches+=("$base")
  done
  if [ ${#matches[@]} -eq 0 ]; then
    echo "No live Claude session matching '$1'."
    return 1
  fi
  if [ ${#matches[@]} -gt 1 ]; then
    echo "More than one. Use the full name:"
    printf '  cc %s\n' "${matches[@]}"
    return 1
  fi
  __orion_cc_attach "${matches[0]}"
}

claude() {
  if ! __orion_cc_should_wrap "$@"; then
    command claude "$@"
    return
  fi
  local name conf_args=() tries=0
  name=$(__orion_cc_name)
  # A saved row under this name belongs to an older session: its exit status and id are not ours.
  while { [ -f "$__orion_cc_ended_dir/$name.txt" ] || tmux -L "$name" has-session 2>/dev/null; } && [ $tries -lt 5 ]; do
    name=$(__orion_cc_name)
    tries=$((tries + 1))
  done
  [ -f "$__orion_cc_conf" ] && conf_args=(-f "$__orion_cc_conf")
  # -n "$name": remain-on-exit-format can read #{window_name}; #{session_name} is empty when dead.
  tmux -L "$name" "${conf_args[@]}" new-session -s "$name" -n "$name" -c "$PWD" -- claude "$@"
  local rc=$?
  __orion_cc_consume_resume "$name"
  local resume_rc=$?
  # Not resuming: return Claude's own exit status (saved by the pane-died hook), not tmux's.
  if [ "${__orion_cc_did_resume:-}" = 1 ]; then
    unset __orion_cc_did_resume
    return "$resume_rc"
  fi
  __orion_cc_say_left "$name" "$rc"
  [ "${__orion_cc_refused:-}" = 1 ] && return 1  # not the ended session's own status
  local st
  st=$(sed -n 's/^status=//p' "$__orion_cc_ended_dir/$name.txt" 2>/dev/null | head -1)
  [[ "$st" =~ ^[0-9]+$ ]] && return "$st"
  return $rc
}

# Best-effort. A missing helper must not break the list or the exit status.
# The warning is printed by the caller: this function is often inside a
# redirect, and a flag set in that subshell would not stick.
__orion_cc_session_brief() {
  [ -n "${__orion_cc_repo:-}" ] && [ -d "${__orion_cc_repo}/orion" ] || return 1
  PYTHONPATH="$__orion_cc_repo" timeout 3 python3 -m orion.dev_universe.session_brief "$@"
}

__orion_cc_warn_missing_brief() {
  [ -n "${__orion_cc_repo:-}" ] && [ -d "${__orion_cc_repo}/orion" ] && return 0
  [ "${__orion_cc_brief_warned:-}" = 1 ] && return 0
  __orion_cc_brief_warned=1
  echo "claude-tmux: session brief helper missing (re-run scripts/install_claude_tmux.sh)" >&2
}

# One numbered row: helper line 1, then an indented line 2. Falls back to name and folder.
__orion_cc_print_choice() {
  local i="$1" name="$2" state="$3" path="$4" sid="$5"
  local label line1 rest line shown
  __orion_cc_warn_missing_brief
  # The list word stays `brief`. The menu says what that pane is.
  shown="$state"
  if [ "$state" = brief ]; then
    shown="ended, brief on screen"
  fi
  label=$(__orion_cc_session_brief list-label --session "$sid" --tmux "$name" --cwd "$path" --state "$shown" 2>/dev/null) || label=""
  if [ -z "$label" ]; then
    printf '  %s) %s  %s  (%s)\n' "$i" "$shown" "$name" "$path"
    return 0
  fi
  line1=${label%%$'\n'*}
  printf '  %s) %s\n' "$i" "$line1"
  rest=${label#"$line1"}
  rest=${rest#$'\n'}
  if [ -n "$rest" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
      line="${line#"${line%%[![:space:]]*}"}"
      [ -n "$line" ] && printf '    %s\n' "$line"
    done <<< "$rest"
  fi
}

# The list's line for one cc-* tmux server that answers.
__orion_cc_live_row() {
  local name="$1" dead att path cmd sid saved
  # A wedged tmux server must not stall every SSH login: one second each, at most.
  IFS=$'\t' read -r dead att path cmd < <(timeout 1 tmux -L "$name" display-message -p '#{pane_dead}	#{session_attached}	#{pane_current_path}	#{pane_start_command}' 2>/dev/null) || return 0
  sid=$(sed -n 's/^session=//p' "$__orion_cc_ended_dir/$name.txt" "$__orion_cc_ended_dir/$name.live" 2>/dev/null | head -1)
  # brief only while the pane is alive. A dead pane is ended even when the
  # brief flags or the show-brief command are still set.
  if { [ -f "$__orion_cc_ended_dir/$name.showing" ] || [[ "$cmd" == *show-brief* ]]; } && [ "$dead" != 1 ]; then
    saved=$(sed -n 's/^cwd=//p' "$__orion_cc_ended_dir/$name.txt" 2>/dev/null | head -1)
    [ -n "$saved" ] && path="$saved"
    printf '%s\tbrief\t%s\t%s\n' "$name" "$path" "$sid"
  elif [ "$dead" = 1 ]; then
    path=$(sed -n 's/^cwd=//p' "$__orion_cc_ended_dir/$name.txt" 2>/dev/null | head -1)
    printf '%s\tended\t%s\t%s\n' "$name" "$path" "$sid"
  elif [ "$att" = 0 ]; then printf '%s\twaiting\t%s\t%s\n' "$name" "$path" "$sid"
  else printf '%s\topen\t%s\t%s\n' "$name" "$path" "$sid"
  fi
}

# Every Claude session in a cc-* tmux server, one line each:
#   <name> TAB <state> TAB <folder> TAB <session id>
# state: waiting (running, no window), open (running, a window is attached), brief (Claude
# ended, show-brief is on the pane, and the pane is still alive), ended (the pane is
# dead, even if .showing or a show-brief command is still set), closed (ended in the
# last 3 days; only its saved id is left).
__orion_cc_list() {
  local dir sock name sid cwd line f seen=" " n=0
  dir="${TMUX_TMPDIR:-/tmp}/tmux-$(id -u)"
  # 16 at once: one after another took 20 seconds for 230 sessions. Each writes its one line whole.
  while IFS= read -r line; do
    printf '%s\n' "$line"
    seen="$seen${line%%$'\t'*} "
  done < <(
    for sock in "$dir"/cc-*; do
      [ -S "$sock" ] || continue
      __orion_cc_live_row "${sock##*/}" &
      n=$((n + 1))
      [ $((n % 16)) -eq 0 ] && wait
    done | sort
  )
  for f in $(find "$__orion_cc_ended_dir" -maxdepth 1 -name 'cc-*.txt' -mtime -3 2>/dev/null | sort); do
    name=${f##*/}
    name=${name%.txt}
    [[ "$seen" == *" $name "* ]] && continue
    # Closed: no live socket. A browser r left .resume and nobody consumed it.
    # .showing and .briefed are the brief pane's flags; they are stale too.
    rm -f "$__orion_cc_ended_dir/$name.resume" \
      "$__orion_cc_ended_dir/$name.showing" \
      "$__orion_cc_ended_dir/$name.briefed"
    sid="" cwd=""
    while IFS= read -r line || [ -n "$line" ]; do
      case "$line" in
        session=*) [ -z "$sid" ] && sid="${line#session=}" ;;
        cwd=*) [ -z "$cwd" ] && cwd="${line#cwd=}" ;;
      esac
    done < "$f"
    [ -n "$sid" ] || continue
    printf '%s\tclosed\t%s\t%s\n' "$name" "$cwd" "$sid"
  done
}

# Sessions still running whose window is gone (kept for the login notice and the map's docs).
__orion_cc_detached() {
  __orion_cc_list | awk -F'\t' '$2 == "waiting" {print $1}'
}

# claude-reopen: the 20 newest. claude-reopen <words>: the ones with those words in the title, name, folder or last prompt.
claude-reopen() {
  local all=() rows=() out=() row i pick name state path sid line1 line2 total match="$*"
  unset __orion_cc_brief_warned
  while IFS= read -r row; do [ -n "$row" ] && all+=("$row"); done < <(__orion_cc_list)
  if [ ${#all[@]} -eq 0 ]; then echo "No Claude sessions to reopen. Map: $__orion_cc_map"; return 0; fi
  if [ -n "${__orion_cc_repo:-}" ] && [ -d "${__orion_cc_repo}/orion" ]; then
    mapfile -t out < <(printf '%s\n' "${all[@]}" | PYTHONPATH="$__orion_cc_repo" timeout 30 python3 -m orion.dev_universe.session_brief choices --match "$match" 2>/dev/null)
  fi
  if [[ "${out[0]:-}" =~ ^[0-9]+$ ]]; then
    total="${out[0]}"
    rows=("${out[@]:1}")
    for i in "${!rows[@]}"; do
      # Not read: a tab is whitespace to it, so an empty field would shift the ones after it.
      line2="${rows[$i]##*$'\t'}"
      line1="${rows[$i]%$'\t'*}"
      printf '  %s) %s\n' "$((i + 1))" "${line1##*$'\t'}"
      [ -n "$line2" ] && printf '    %s\n' "$line2"
    done
  else  # no helper: names and folders only, and nothing left out
    for row in "${all[@]}"; do
      [[ "${row,,}" == *"${match,,}"* ]] && rows+=("$row")
    done
    total=${#rows[@]}
    for i in "${!rows[@]}"; do
      IFS=$'\t' read -r name state path sid <<< "${rows[$i]}"
      __orion_cc_print_choice "$((i + 1))" "$name" "$state" "$path" "$sid"
    done
  fi
  if [ "$total" -eq 0 ]; then echo "No session matches '$match'. claude-reopen alone lists the newest."; return 1; fi
  if [ "$total" -gt ${#rows[@]} ]; then
    echo "The ${#rows[@]} newest of $total. For another one: claude-reopen <words from its title, name or folder>"
  fi
  read -r -p "Open which one? " pick
  [[ "$pick" =~ ^[0-9]+$ ]] && [ "$pick" -ge 1 ] && [ "$pick" -le ${#rows[@]} ] || return 0
  row="${rows[$((pick - 1))]}"
  name="${row%%$'\t'*}"; row="${row#*$'\t'}"
  state="${row%%$'\t'*}"; row="${row#*$'\t'}"
  path="${row%%$'\t'*}"; row="${row#*$'\t'}"
  sid="${row%%$'\t'*}"
  case "$state" in
    brief|waiting|open)
      __orion_cc_attach "$name"
      return
      ;;
    *)
      if [ -z "$sid" ]; then echo "Its session id was not saved. Find it on the map: $__orion_cc_map"; return 1; fi
      __orion_cc_folder_ok "$path" "$sid" || return 1
      tmux -L "$name" kill-server 2>/dev/null || true
      # Keep the ended row. Clear the flag so it is not consumed again.
      # A failed resume stays listable.
      if [ -f "$__orion_cc_ended_dir/$name.txt" ]; then
        __orion_cc_write_without_resume "$__orion_cc_ended_dir/$name.txt" "$__orion_cc_ended_dir/$name.txt"
      fi
      rm -f "$__orion_cc_ended_dir/$name.resume"
      (cd "$path" || exit 1; claude --resume "$sid")
      ;;
  esac
}

# The word people reach for; same thing.
claude-resume() { claude-reopen "$@"; }

# On SSH login, say once if sessions are waiting, and where to open them.
if [ -n "$SSH_CONNECTION" ] && [ -z "$TMUX" ] && [ -t 1 ]; then
  read -r __orion_cc_waiting __orion_cc_ended < <(__orion_cc_list | awk -F'\t' '
    $2 == "waiting" {w++} $2 == "brief" || $2 == "ended" || $2 == "closed" {e++} END {print w + 0, e + 0}')
  if [ "$__orion_cc_waiting" -gt 0 ] || [ "$__orion_cc_ended" -gt 0 ]; then
    echo "Claude: $__orion_cc_waiting running with no window, $__orion_cc_ended ended in the last 3 days. Type claude-reopen (map: $__orion_cc_map)"
  fi
  unset __orion_cc_waiting __orion_cc_ended
fi
