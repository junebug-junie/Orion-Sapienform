#!/bin/sh
# Every git hook in Orion's container (core.hooksPath in services/orion-harness-governor/Dockerfile points at links to
# this file, one per hook name). core.hooksPath makes git skip a repo's own .git/hooks, so this runs that hook too.
# Before a push it first runs the private-names check (orion/privacy/pre_push.py); a refusal there stops the push.
name=$(basename "$0")
here=$(dirname "$(readlink -f "$0")")
own="$(git rev-parse --git-common-dir)/hooks/$name"
if [ "$name" = pre-push ]; then
  refs=$(cat)
  printf '%s\n' "$refs" | python3 "$here/pre_push.py" "$@" || exit 1
  [ -x "$own" ] || exit 0
  printf '%s\n' "$refs" | "$own" "$@"
  exit $?
fi
[ -x "$own" ] || exit 0
exec "$own" "$@"
