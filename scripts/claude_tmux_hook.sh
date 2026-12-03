#!/usr/bin/env bash
# tmux hooks for Claude sessions in cc-* tmux servers (see scripts/claude_tmux.conf).
#   claude_tmux_hook.sh track <session> <pane_pid>     # session-created, runs in the background
#   claude_tmux_hook.sh ended <session> <pane> <status> # pane-died
# "track" copies Claude's session id from ~/.claude/sessions/<pid>.json while it runs, because
# Claude deletes that file when it exits. "ended" then saves the id, folder, time and exit
# status, so an ended session can always be resumed (claude-reopen lists it).
set -u
dir="${ORION_CC_ENDED_DIR:-$HOME/.orion/dev-universe/ended}"
sessions="${CLAUDE_SESSIONS_DIR:-$HOME/.claude/sessions}"
mkdir -p "$dir" && chmod 700 "$dir"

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
    # Write then rename: a reader (claude-reopen) never sees the file half-written.
    {
      echo "ended_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      echo "status=$status"
      [ -f "$dir/$name.live" ] && cat "$dir/$name.live"
    } > "$dir/$name.txt.tmp" && mv "$dir/$name.txt.tmp" "$dir/$name.txt"
    rm -f "$dir/$name.live"
    ;;
esac
