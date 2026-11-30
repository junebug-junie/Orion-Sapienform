#!/bin/sh
# Installed as ~/.local/bin/gh (real binary moves to gh.real). Inside Claude Code sessions
# (CLAUDECODE=1) `gh` acts as the orion-claude-bot GitHub App; everywhere else it is Juniper's login.
# Command text stays `gh ...`, so scripts/hooks/pr_draft_gate.py and post_tool_pr_spec_to_orion.py still match.
# Off switch: ORION_GH_AS_USER=1. Never uses the bot for: project, secret, auth, config, extension, alias, ssh-key, gpg-key.
REAL="${ORION_REAL_GH:-$HOME/.local/bin/gh.real}"
BOT_SCRIPT="${ORION_GH_BOT_SCRIPT:-$HOME/.orion/github-app/github_app_bot.py}"
if [ "$CLAUDECODE" = "1" ] && [ -z "$ORION_GH_AS_USER" ] && [ -z "$GH_TOKEN" ] && [ -z "$GITHUB_TOKEN" ]; then
  case "$1" in
    project|secret|auth|config|extension|alias|ssh-key|gpg-key|completion|version|help|--version|--help|"") ;;
    *)
      if TOK="$(ORION_GH_AS_USER=1 python3 "$BOT_SCRIPT" token 2>/dev/null)" && [ -n "$TOK" ]; then
        GH_TOKEN="$TOK"; export GH_TOKEN
      else
        echo "gh shim: WARNING could not get a bot token; this call runs as Juniper's login. Fix: python3 $BOT_SCRIPT token" >&2
      fi ;;
  esac
fi
exec "$REAL" "$@"
