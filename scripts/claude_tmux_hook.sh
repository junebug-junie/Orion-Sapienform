#!/usr/bin/env bash
# tmux hooks for Claude sessions in cc-* tmux servers (see scripts/claude_tmux.conf).
#   claude_tmux_hook.sh track <session> <pane_pid>      # session-created, runs in the background
#   claude_tmux_hook.sh ended <session> <pane> <status> # pane-died
#   claude_tmux_hook.sh show-brief <session>            # respawned pane: print the brief, read one key
#   claude_tmux_hook.sh next <session>                  # your terminal, after Enter: the session it handed off to
# "track" copies Claude's session id from ~/.claude/sessions/<pid>.json while it runs, because
# Claude deletes that file when it exits. "ended" then saves the id, folder, time and exit
# status, and asks the session-brief helper for ended/<name>.brief.txt. It renames the
# window to the session name (so a session started before -n still has a real
# #{window_name}), then respawns the pane into "show-brief", which prints that brief.
# .showing and .briefed are touched before the respawn. A second ended during
# or after that respawn finds .briefed: it keeps Claude's status line, does
# not respawn, and clears .showing. If the respawn fails, both flags are
# removed. Enter leaves. r writes ended/<name>.resume
# (a temp file, then rename) and closes the server, so a shell in claude or claude-reopen
# can start claude --resume. "ended" copies that flag into the txt row, and checks once
# more after the rename so a late r is not lost. A browser-only tab only closes the pane;
# the saved row stays listable. With the flags gone, the dead pane's remain-on-exit
# line is the fallback.
set -u
dir="${ORION_CC_ENDED_DIR:-$HOME/.orion/dev-universe/ended}"
sessions="${CLAUDE_SESSIONS_DIR:-$HOME/.claude/sessions}"
mkdir -p "$dir" && chmod 700 "$dir"

# @REPO@ is replaced at install with the checkout that ran install_claude_tmux.sh.
# Still the placeholder here: this copy lives next to the repo, so its parent is the checkout.
__orion_cc_repo_resolve() {
  local marker="@REPO@"
  if [ "${marker#@}" = "REPO@" ]; then
    (cd "$(dirname "$0")/.." && pwd)
    return
  fi
  printf '%s' "$marker"
}

__orion_cc_write_brief() {
  local repo
  repo=$(__orion_cc_repo_resolve) || return 0
  if [ -z "$repo" ] || [ ! -d "$repo/orion" ]; then
    echo "claude-tmux: session brief helper missing (re-run scripts/install_claude_tmux.sh)" >&2
    return 0
  fi
  # PYTHONSAFEPATH: python -m would otherwise load orion/ from the current folder first, and that
  # is the session's own worktree, which can be older than this helper.
  PYTHONSAFEPATH=1 PYTHONPATH="$repo" timeout 8 python3 -m orion.dev_universe.session_brief write-brief \
    --tmux "$1" --ended-dir "$dir" >/dev/null 2>&1 || true
}

# Write the ended row. keep=1 adds resume=1. A test may set ORION_CC_ENDED_RACE_HOOK
# to an executable path; it runs once after the temp file is written and before rename.
__orion_cc_write_ended() {
  local name="$1" status="$2" keep="$3"
  {
    echo "ended_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "status=$status"
    if [ -f "$dir/$name.live" ]; then
      cat "$dir/$name.live"
    fi
    if [ "$keep" = 1 ]; then
      echo "resume=1"
    fi
  } > "$dir/$name.txt.tmp" || return 0
  if [ -n "${ORION_CC_ENDED_RACE_HOOK:-}" ]; then
    if [ -x "$ORION_CC_ENDED_RACE_HOOK" ]; then
      "$ORION_CC_ENDED_RACE_HOOK" || true
    fi
    unset ORION_CC_ENDED_RACE_HOOK
  fi
  mv "$dir/$name.txt.tmp" "$dir/$name.txt"
}

# Leaving clears the brief off the screen, so the next session's name is printed once more in
# the terminal underneath. detach-client -E makes each attached client run this as it leaves,
# so it works for a plain "tmux -L <name> attach" too, not only for the claude function.
__orion_cc_print_next() {
  local repo
  repo=$(__orion_cc_repo_resolve) || return 0
  [ -n "$repo" ] && [ -d "$repo/orion" ] || return 0
  PYTHONSAFEPATH=1 PYTHONPATH="$repo" timeout 3 python3 -m orion.dev_universe.session_brief next \
    --tmux "$1" --ended-dir "$dir" 2>/dev/null || true
}

field() {  # field <json file> <key>: a top-level string value, without needing jq
  sed -n "s/.*\"$2\"[[:space:]]*:[[:space:]]*\"\([^\"]*\)\".*/\1/p" "$1" | head -1
}

# Print the brief in this pane and wait for one key. Does not start claude --resume;
# the outer shell still does that after kill-session, from the .resume flag.
__orion_cc_show_brief() {
  local name="$1" brief status lines cap key resume_now
  brief="$dir/$name.brief.txt"
  printf '\033[H\033[2J'
  status=""
  if [ -f "$dir/$name.txt" ]; then
    status=$(sed -n 's/^status=//p' "$dir/$name.txt" | head -1)
  fi
  if [ -n "$status" ]; then
    printf 'Claude ended (exit %s).\n' "$status"
  else
    printf 'Claude ended.\n'
  fi
  if [ ! -s "$brief" ]; then
    printf 'No brief text.\n'
  else
    lines=$(tput lines 2>/dev/null) || lines=40
    case "$lines" in
      ''|*[!0-9]*) lines=40 ;;
    esac
    cap=$((lines - 5))
    if [ "$cap" -lt 1 ]; then
      cap=1
    fi
    total=$(awk 'END { print NR+0 }' "$brief")
    head -n "$cap" "$brief"
    if [ "$total" -gt "$cap" ]; then
      printf '(showing %s of %s lines)\n' "$cap" "$total"
    fi
  fi
  printf 'Enter=leave  r=resume\n'
  printf '%s\n' "$brief"
  resume_now=0
  while IFS= read -r -s -n 1 key; do
    case "$key" in
      r|R)
        resume_now=1
        break
        ;;
      ""|$'\r'|$'\n')
        break
        ;;
    esac
  done
  if [ "$resume_now" = 1 ]; then
    printf 'resume=1\n' > "$dir/$name.resume.tmp" && mv "$dir/$name.resume.tmp" "$dir/$name.resume"
  fi
  rm -f "$dir/$name.showing"
  if [ "$resume_now" != 1 ]; then
    tmux -L "$name" detach-client -s "$name" \
      -E "ORION_CC_ENDED_DIR=$(printf %q "$dir") $(printf %q "$0") next $name" 2>/dev/null || true
  fi
  tmux -L "$name" kill-session || true
}

case "${1:-}" in
  track)
    name="$2" pid="$3"
    while kill -0 "$pid" 2>/dev/null; do
      f="$sessions/$pid.json"
      if [ -f "$f" ]; then
        sid=$(field "$f" sessionId) cwd=$(field "$f" cwd)
        [ -n "$sid" ] && printf 'session=%s\ncwd=%s\n' "$sid" "$cwd" > "$dir/$name.live.tmp" && mv "$dir/$name.live.tmp" "$dir/$name.live"
      fi
      sleep 5
    done
    ;;
  ended)
    name="$2" pane="$3" status="${4:-}"
    # A later death is the brief pane or kill-session, not Claude. Keep the
    # status line from the first exit. Do not respawn. Drop .showing if the
    # brief pane is gone.
    if [ -f "$dir/$name.briefed" ]; then
      rm -f "$dir/$name.showing"
      exit 0
    fi
    # r can land before this rewrite finishes. Keep the flag if .resume exists
    # or the old txt already said resume=1. Check .resume again after the
    # rename: it can appear in that gap, and one more write keeps it.
    resume_keep=0
    if [ -f "$dir/$name.resume" ]; then
      resume_keep=1
    elif [ -f "$dir/$name.txt" ]; then
      if [ "$(sed -n 's/^resume=//p' "$dir/$name.txt" | head -1)" = 1 ]; then
        resume_keep=1
      fi
    fi
    __orion_cc_write_ended "$name" "$status" "$resume_keep"
    if [ "$resume_keep" != 1 ] && [ -f "$dir/$name.resume" ]; then
      __orion_cc_write_ended "$name" "$status" 1
    fi
    rm -f "$dir/$name.live"
    __orion_cc_write_brief "$name" || true
    # Sessions started before -n have a window name that is not the cc-* id.
    # #{window_name} is what the dead-pane fallback line prints. Rename first,
    # so a failed respawn still points at the real brief file.
    tmux -L "$name" rename-window -t "$pane" "$name" || true
    # Touch both flags before respawn. A second ended during or after this
    # respawn sees .briefed and will not rewrite status or respawn again.
    # If this respawn fails, remove both so the dead pane stays a real exit.
    touch "$dir/$name.showing" "$dir/$name.briefed" || true
    if ! tmux -L "$name" respawn-pane -k -t "$pane" -- "$0" show-brief "$name"; then
      rm -f "$dir/$name.showing" "$dir/$name.briefed"
    fi
    ;;
  show-brief)
    name="${2:-}"
    case "$name" in
      ""|*[!A-Za-z0-9_-]*) exit 0 ;;
    esac
    __orion_cc_show_brief "$name"
    ;;
  next)
    name="${2:-}"
    case "$name" in
      ""|*[!A-Za-z0-9_-]*) exit 0 ;;
    esac
    __orion_cc_print_next "$name"
    ;;
  resume)
    name="${2:-}"
    case "$name" in
      ""|*[!A-Za-z0-9_-]*) exit 0 ;;
    esac
    printf 'resume=1\n' > "$dir/$name.resume.tmp" && mv "$dir/$name.resume.tmp" "$dir/$name.resume"
    ;;
esac
