#!/usr/bin/env bash
# tmux hooks for Claude sessions in cc-* tmux servers (see scripts/claude_tmux.conf).
#   claude_tmux_hook.sh track <session> <pane_pid>     # session-created, runs in the background
#   claude_tmux_hook.sh ended <session> <pane> <status> # pane-died
# "track" copies Claude's session id from ~/.claude/sessions/<pid>.json while it runs, because
# Claude deletes that file when it exits. "ended" then saves the id, folder, time and exit
# status, and asks the session-brief helper for ended/<name>.brief.txt. "resume" appends
# resume=1 so a shell in claude or claude-reopen can start claude --resume (the dead
# pane's r key). A browser-only tab only closes the pane; the saved row stays listable.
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
  [ -n "$repo" ] && [ -d "$repo/orion" ] || return 0
  PYTHONPATH="$repo" timeout 8 python3 -m orion.dev_universe.session_brief write-brief \
    --tmux "$1" --ended-dir "$dir" >/dev/null 2>&1 || true
}

field() {  # field <json file> <key>: a top-level string value, without needing jq
  sed -n "s/.*\"$2\"[[:space:]]*:[[:space:]]*\"\([^\"]*\)\".*/\1/p" "$1" | head -1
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
    # r can land before this rewrite finishes. Keep resume=1 if it is already there.
    resume_keep=""
    if [ -f "$dir/$name.txt" ]; then
      resume_keep=$(sed -n 's/^resume=//p' "$dir/$name.txt" | head -1)
    fi
    # Write then rename: a reader (claude-reopen) never sees the file half-written.
    # `if` so a missing live file or resume flag still counts as success and the mv runs.
    {
      echo "ended_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      echo "status=$status"
      if [ -f "$dir/$name.live" ]; then
        cat "$dir/$name.live"
      fi
      if [ "$resume_keep" = 1 ]; then
        echo "resume=1"
      fi
    } > "$dir/$name.txt.tmp" && mv "$dir/$name.txt.tmp" "$dir/$name.txt"
    rm -f "$dir/$name.live"
    __orion_cc_write_brief "$name" || true
    ;;
  resume)
    name="${2:-}"
    case "$name" in
      ""|*[!A-Za-z0-9_-]*) exit 0 ;;
    esac
    printf 'resume=1\n' >> "$dir/$name.txt"
    ;;
esac
