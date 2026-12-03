#!/bin/sh
# Installs the gh shim on this host: moves the real gh to ~/.local/bin/gh.real, writes scripts/gh_shim.sh as
# ~/.local/bin/gh, and copies the token script beside the app key (so pruning a worktree cannot break gh).
#
# The shim is written IN PLACE (same inode) once it exists: Hub and harness-governor bind-mount
# ~/.local/bin/gh as a single file (/usr/local/bin/gh; HUB_AGENT_GH_BIN_HOST, HARNESS_FCC_GH_BIN_HOST), and a
# single-file bind mount keeps pointing at the old inode when a file is replaced by rename. The cost: a gh
# call that starts during the short refill can misread the file once.
#
#   scripts/install_gh_shim.sh                  install; refused unless run from the primary checkout on
#                                               branch main (so an old worktree can never downgrade it)
#   scripts/install_gh_shim.sh --force-from-here  install this checkout's copy anyway (tests, emergencies)
#   scripts/install_gh_shim.sh --check          exit 1 when the installed files differ from origin/main's.
#                                               With no shim at $BIN (inside Hub or harness-governor) it checks
#                                               the gh that runs there instead (the host's copy, bind-mounted),
#                                               or says nothing is installed and exits 0.
#   scripts/install_gh_shim.sh --session-start  Claude Code SessionStart hook: never installs; one warning
#                                               line on drift from origin/main, else silent; always exit 0
#
# The expected copy is origin/main's (git show origin/main:scripts/...), never this checkout's, so --check
# gives the same answer from any worktree. ORION_GH_SHIM_EXPECT_WORKTREE=1 (tests) compares with this
# checkout's files instead.
#
# Every install appends one line to ~/.orion/gh_shim_installs.log (ORION_GH_SHIM_INSTALL_LOG): time, mode
# (main or force-from-here), checkout, commit, marker. The post-pull rebuild runs a plain install when --check
# reports drift (scripts/rebuild_services_from_git_diff.sh, GH_SHIM line).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="${ORION_GH_SHIM_BIN:-$HOME/.local/bin}"
APPDIR="${ORION_GITHUB_APP_DIR:-$HOME/.orion/github-app}"

# ORION_GH_SHIM_EXPECT_REF (the post-pull rebuild sets it to the commit it deployed) replaces origin/main.
REF="${ORION_GH_SHIM_EXPECT_REF:-origin/main}"
expected() {   # $1: file name under scripts/
  if [ "$ORION_GH_SHIM_EXPECT_WORKTREE" = "1" ]; then cat "$DIR/$1"; else git -C "$DIR" show "$REF:scripts/$1"; fi
}

check() {
  rc=0; shim="$BIN/gh"
  set -- "gh_shim.sh:$BIN/gh" "github_app_bot.py:$APPDIR/github_app_bot.py"   # quoted list: paths may hold spaces
  if [ ! -e "$BIN/gh.real" ]; then
    # Inside Hub or harness-governor, HOME is /root and nothing was installed at $BIN. The gh that runs there is
    # the host's file bind-mounted at /usr/local/bin/gh, with gh.real beside it. Check that file, not paths the
    # installer never wrote (Orion's review of PR #4366, round 2, Q1). The containers mount no token script.
    run="$(command -v gh 2>/dev/null || true)"
    if [ -n "$run" ] && [ -f "$(dirname "$run")/gh.real" ]; then
      echo "note: no $BIN/gh.real, so nothing was installed at $BIN. Checking the gh that runs here: $run (in Hub and harness-governor, the host's copy through a bind mount)." >&2
      shim="$run"; set -- "gh_shim.sh:$run"
      [ -f "$APPDIR/github_app_bot.py" ] && set -- "$@" "github_app_bot.py:$APPDIR/github_app_bot.py"
    else
      echo "note: no $BIN/gh.real and no shim on PATH, so no shim is installed here. Nothing to check. Run --check on the host." >&2
      return 0
    fi
  fi
  for pair in "$@"; do
    name="${pair%%:*}"; dst="${pair#*:}"
    want="$(expected "$name" 2>/dev/null)" || { echo "CANNOT READ $REF:scripts/$name (git fetch?)" >&2; return 2; }
    if [ -f "$dst" ] && [ "$want" = "$(cat "$dst")" ]; then echo "ok     $dst"; else echo "DRIFT  $dst differs from $REF:scripts/$name" >&2; rc=1; fi
  done
  echo "origin/main: $(expected gh_shim.sh 2>/dev/null | grep -m1 '^# orion-gh-shim:' || echo 'no marker')"
  echo "installed:   $(grep -m1 '^# orion-gh-shim:' "$shim" 2>/dev/null || echo 'no marker')"
  return $rc
}

case "$1" in
  --session-start)
    [ -e "$BIN/gh.real" ] || exit 0   # no shim on this host
    if ! check >/dev/null 2>&1; then
      echo "gh shim DRIFT: installed $BIN/gh ($(grep -m1 '^# orion-gh-shim:' "$BIN/gh" 2>/dev/null || echo 'no marker')) differs from origin/main ($(expected gh_shim.sh 2>/dev/null | grep -m1 '^# orion-gh-shim:' || echo 'no marker')). Run scripts/install_gh_shim.sh from the primary checkout on main."
    fi
    exit 0 ;;
  --check)
    check; exit $? ;;
  --force-from-here) MODE=force-from-here ;;
  "")
    MODE=main
    top="$(git -C "$DIR" rev-parse --show-toplevel 2>/dev/null)"
    gitdir="$(cd "$top" && git rev-parse --absolute-git-dir 2>/dev/null)"
    common="$(cd "$top" && cd "$(git rev-parse --git-common-dir)" && pwd)"
    branch="$(git -C "$DIR" branch --show-current 2>/dev/null)"
    if [ "$gitdir" != "$common" ] || [ "$branch" != "main" ]; then
      echo "refused: install only from the primary checkout on main (here: ${top:-?} on ${branch:-?})." >&2
      echo "An older checkout would downgrade the shim that Hub and harness-governor run. Override: --force-from-here" >&2
      exit 1
    fi ;;
  *) echo "usage: $0 [--check | --session-start | --force-from-here]" >&2; exit 2 ;;
esac

if [ -e "$BIN/gh.real" ] && [ ! -f "$BIN/gh.real" ]; then
  # Docker creates a missing bind-mount source as a root-owned directory (Hub/harness-governor mount gh.real).
  # Never write the shim over the real gh because of that: stop and say how to fix it.
  echo "refused: $BIN/gh.real exists but is not a file (a directory docker created?). Remove it (sudo rmdir $BIN/gh.real), then run this again." >&2
  exit 1
fi
if [ ! -e "$BIN/gh.real" ]; then
  [ -e "$BIN/gh" ] && head -c 4 "$BIN/gh" | grep -q ELF || { echo "no real gh binary at $BIN/gh" >&2; exit 1; }
  mv "$BIN/gh" "$BIN/gh.real"
fi
mkdir -p "$APPDIR"; cp "$DIR/github_app_bot.py" "$APPDIR/github_app_bot.py"
if [ -f "$BIN/gh" ]; then
  # Same inode, so bind mounts see the new text. Copy to a temp file first so the truncate-and-refill
  # window is one short local write.
  cp "$DIR/gh_shim.sh" "$BIN/gh.tmp.$$"; cat "$BIN/gh.tmp.$$" > "$BIN/gh"; rm -f "$BIN/gh.tmp.$$"
else
  cp "$DIR/gh_shim.sh" "$BIN/gh"
fi
chmod +x "$BIN/gh"
marker="$(grep -m1 '^# orion-gh-shim:' "$BIN/gh" | sed 's/^# //')"
echo "installed $BIN/gh (real gh: $BIN/gh.real); # $marker"
# One line per install, so a later reader can see who installed what and from where (Orion, PR #4366 r2 Q4).
LOG="${ORION_GH_SHIM_INSTALL_LOG:-$HOME/.orion/gh_shim_installs.log}"
{ mkdir -p "$(dirname "$LOG")" && printf '%s mode=%s checkout=%s head=%s bin=%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    "$MODE" "$(git -C "$DIR" rev-parse --show-toplevel 2>/dev/null || echo "$DIR")" \
    "$(git -C "$DIR" rev-parse --short HEAD 2>/dev/null || echo '?')" "$BIN" "$marker" >> "$LOG"; } 2>/dev/null \
  || echo "warning: could not append to $LOG" >&2
