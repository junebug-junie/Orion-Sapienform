#!/bin/sh
# Run `gh` as the orion-claude[bot] GitHub App instead of Juniper's login.
# Usage: scripts/gh_bot.sh pr create --draft ...
# Needs the one-time setup in scripts/github_app_bot.py (register, install).
# Caveat: GitHub Apps cannot use user-owned Projects v2 (`gh project ...`); use plain `gh` for those.
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
GH_TOKEN="$(python3 "$DIR/github_app_bot.py" token)" || { echo "gh_bot: no bot token; run: python3 scripts/github_app_bot.py register" >&2; exit 2; }
export GH_TOKEN
exec gh "$@"
