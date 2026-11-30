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
# flag, so `gh -R o/r project list` is still a project call. Known gap: running an installed extension
# (`gh <ext>`) or a user alias does get the bot token; only `gh extension ...` and `gh alias ...` skip it.
# -R/--repo is passed to the token script as ORION_GITHUB_APP_REPO (unless already set).
#
# The token script needs PyJWT only when it mints a new token. The shim tries ORION_GH_BOT_PYTHON, then
# python3 on PATH, then /usr/bin/python3 and /usr/local/bin/python3, and uses the first that succeeds.
REAL="${ORION_REAL_GH:-$HOME/.local/bin/gh.real}"
BOT_SCRIPT="${ORION_GH_BOT_SCRIPT:-$HOME/.orion/github-app/github_app_bot.py}"
if [ "$CLAUDECODE" = "1" ] && [ -z "$ORION_GH_AS_USER" ] && [ -z "$GH_TOKEN" ] && [ -z "$GITHUB_TOKEN" ]; then
  SUB=""; SKIP=""; REPO=""
  for a in "$@"; do
    if [ -n "$SKIP" ]; then SKIP=""; REPO="$a"; continue; fi
    case "$a" in
      -R|--repo) SKIP=1 ;;
      --repo=*) REPO="${a#--repo=}" ;;
      -*) ;;
      *) SUB="$a"; break ;;
    esac
  done
  case "$SUB" in
    project|secret|auth|config|extension|alias|ssh-key|gpg-key|completion|version|help|"") ;;
    *)
      if [ -n "$REPO" ] && [ -z "$ORION_GITHUB_APP_REPO" ]; then ORION_GITHUB_APP_REPO="$REPO"; export ORION_GITHUB_APP_REPO; fi
      TOK=""; WHY="no python3 could run $BOT_SCRIPT"
      # Error text only (never the token). No mktemp: errors go to /dev/null and WHY says less.
      ERRF="$(mktemp 2>/dev/null)" || ERRF=""
      for PY in "$ORION_GH_BOT_PYTHON" python3 /usr/bin/python3 /usr/local/bin/python3; do
        [ -n "$PY" ] || continue
        command -v "$PY" >/dev/null 2>&1 || continue
        RC=0
        TOK="$(ORION_GH_AS_USER=1 "$PY" "$BOT_SCRIPT" token 2>"${ERRF:-/dev/null}")" || RC=$?
        [ "$RC" = 0 ] && [ -n "$TOK" ] && break
        TOK=""
        WHY="$PY exit $RC"
        [ -n "$ERRF" ] && WHY="$WHY: $(tail -n 1 "$ERRF" 2>/dev/null)"
        # Try the next interpreter only when this one could not run the script or lacks PyJWT (exit 3).
        # Any other failure (no app, no remote, GitHub down) would fail the same way again.
        case "$RC" in 3|126|127) ;; *) break ;; esac
      done
      [ -n "$ERRF" ] && rm -f "$ERRF"
      if [ -n "$TOK" ]; then
        GH_TOKEN="$TOK"; export GH_TOKEN
      else
        echo "gh shim: WARNING could not get a bot token ($WHY); this call runs as Juniper's login. Fix: python3 $BOT_SCRIPT token" >&2
      fi ;;
  esac
fi
exec "$REAL" "$@"
