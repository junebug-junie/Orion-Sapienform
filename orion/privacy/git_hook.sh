#!/bin/sh
# Every git hook in Orion's container (core.hooksPath in services/orion-harness-governor/Dockerfile points at links to
# this file, one per hook name). That makes git skip a repo's own hooks, so this runs the repo's hook too: from the
# folder its own core.hooksPath names (husky and others), else from .git/hooks.
# The image's own python3 runs the check: one from a virtual environment lacks what it needs to reach the database.
# Before a push it first runs the private-names check (orion/privacy/pre_push.py); a refusal there stops the push.
name=$(basename "$0")
me=$(readlink -f "$0")
folder=$(git config --worktree --type=path --get core.hooksPath 2>/dev/null) \
  || folder=$(git config --local --type=path --get core.hooksPath) \
  || folder="$(git rev-parse --git-common-dir)/hooks"
own="$folder/$name"
[ "$(readlink -f "$own")" != "$me" ] || own=/dev/null
if [ "$name" = pre-push ]; then
  refs=$(cat)
  printf '%s\n' "$refs" | "${ORION_HOOK_PYTHON:-/usr/local/bin/python3}" "$(dirname "$me")/pre_push.py" "$@" || exit 1
  [ -x "$own" ] || exit 0
  printf '%s\n' "$refs" | "$own" "$@"
  exit $?
fi
[ -x "$own" ] || exit 0
exec "$own" "$@"
