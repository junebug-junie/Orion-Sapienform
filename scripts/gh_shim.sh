#!/bin/sh
# Installed as ~/.local/bin/gh (real binary moves to gh.real). Inside Claude Code sessions
# (CLAUDECODE=1) `gh` acts as the orion-claude-bot GitHub App, unless the session already has
# GH_TOKEN or GITHUB_TOKEN; everywhere else it is Juniper's login.
#
# A token that is already set always wins. The shim never overwrites a token it did not mint:
# Orion's own lanes inject GH_TOKEN (a PAT for orion-sapienform) on purpose, so Orion keeps
# speaking as orion-sapienform, not as the bot.
#
# Command text stays `gh ...`, so scripts/hooks/pr_draft_gate.py and post_tool_pr_spec_to_orion.py still match.
# Off switch: ORION_GH_AS_USER=1. Never uses the bot for: project, secret, auth, config, extension, alias,
# ssh-key, gpg-key, completion, version, help. The subcommand is the first word that is not a gh global
# flag, so `gh -R o/r project list` is still a project call.
#
# The token script needs PyJWT only when it mints a new token. The shim tries ORION_GH_BOT_PYTHON, then
# python3 on PATH, then /usr/bin/python3 and /usr/local/bin/python3, and uses the first that succeeds.
REAL="${ORION_REAL_GH:-$HOME/.local/bin/gh.real}"
BOT_SCRIPT="${ORION_GH_BOT_SCRIPT:-$HOME/.orion/github-app/github_app_bot.py}"
if [ "$CLAUDECODE" = "1" ] && [ -z "$ORION_GH_AS_USER" ] && [ -z "$GH_TOKEN" ] && [ -z "$GITHUB_TOKEN" ]; then
  SUB=""; SKIP=""
  for a in "$@"; do
    if [ -n "$SKIP" ]; then SKIP=""; continue; fi
    case "$a" in
      -R|--repo) SKIP=1 ;;
      -*) ;;
      *) SUB="$a"; break ;;
    esac
  done
  case "$SUB" in
    project|secret|auth|config|extension|alias|ssh-key|gpg-key|completion|version|help|"") ;;
    *)
      TOK=""; WHY="no python3 could run $BOT_SCRIPT"
      ERRF="$(mktemp 2>/dev/null || echo "/tmp/gh_shim.$$")"
      for PY in "$ORION_GH_BOT_PYTHON" python3 /usr/bin/python3 /usr/local/bin/python3; do
        [ -n "$PY" ] || continue
        command -v "$PY" >/dev/null 2>&1 || continue
        if TOK="$(ORION_GH_AS_USER=1 "$PY" "$BOT_SCRIPT" token 2>"$ERRF")" && [ -n "$TOK" ]; then
          break
        fi
        TOK=""
        WHY="$PY: $(tail -n 1 "$ERRF" 2>/dev/null)"
      done
      rm -f "$ERRF"
      if [ -n "$TOK" ]; then
        GH_TOKEN="$TOK"; export GH_TOKEN
      else
        echo "gh shim: WARNING could not get a bot token ($WHY); this call runs as Juniper's login. Fix: python3 $BOT_SCRIPT token" >&2
      fi ;;
  esac
fi
exec "$REAL" "$@"
