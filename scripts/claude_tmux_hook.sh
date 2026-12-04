#!/usr/bin/env bash
# tmux hooks for Claude sessions in cc-* tmux servers (see scripts/claude_tmux.conf).
#   claude_tmux_hook.sh track <session> <pane_pid>     # session-created, runs in the background
#   claude_tmux_hook.sh ended <session> <pane> <status> # pane-died
# "track" copies Claude's session id from ~/.claude/sessions/<pid>.json while it runs, because
# Claude deletes that file when it exits. "ended" then saves the id, folder, time and exit
# status, and asks the session-brief helper for ended/<name>.brief.txt. "resume" writes
# ended/<name>.resume (a temp file, then rename) so a shell in claude or claude-reopen
# can start claude --resume (the dead pane's r key). "ended" copies that flag into the
# txt row, and checks once more after the rename so a late r is not lost. A browser-only
# tab only closes the pane; the saved row stays listable.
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
  PYTHONPATH="$repo" timeout 8 python3 -m orion.dev_universe.session_brief write-brief \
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
    ;;
  resume)
    name="${2:-}"
    case "$name" in
      ""|*[!A-Za-z0-9_-]*) exit 0 ;;
    esac
    printf 'resume=1\n' > "$dir/$name.resume.tmp" && mv "$dir/$name.resume.tmp" "$dir/$name.resume"
    ;;
esac
