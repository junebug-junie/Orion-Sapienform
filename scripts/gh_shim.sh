#!/bin/sh
# orion-gh-shim: 10
# (Bump the number above on every change. `scripts/install_gh_shim.sh --check` compares the installed copy
# with the repo copy byte for byte and prints both marker lines.)
#
# Installed as ~/.local/bin/gh (real binary moves to gh.real). Inside Claude Code sessions
# (CLAUDECODE=1) `gh` acts as the orion-claude-bot GitHub App, unless the session already has
# GH_TOKEN or GITHUB_TOKEN; everywhere else it is Juniper's login.
#
# A token that is already set always wins. The shim never overwrites a token it did not mint:
# Orion's own lanes (Hub and harness-governor containers, which bind-mount this file as
# /usr/local/bin/gh) inject GH_TOKEN (a PAT for orion-sapienform) on purpose, so Orion keeps
# speaking as orion-sapienform, not as the bot.
#
# Command text stays `gh ...`, so scripts/hooks/pr_draft_gate.py and post_tool_pr_spec_to_orion.py still match.
# Off switch: ORION_GH_AS_USER=1. Never uses the bot for: project, secret, auth, config, extension, alias,
# ssh-key, gpg-key, completion, version, help. gh accepts flags anywhere, so the whole argument list is
# scanned: the subcommand is the first word that is not a flag or a flag's value, and -R/--repo is read
# wherever it is. Known gap: running an installed extension (`gh <ext>`) or a user alias does get the bot
# token; only `gh extension ...` and `gh alias ...` skip it (#4064).
# -R/--repo is passed to the token script as ORION_GITHUB_APP_REPO (unless already set).
#
# Fail closed for writes: when no bot token can be had, anything not known to be a read exits 3 instead
# of running as Juniper's login. Known reads: verbs list, view, status, diff, checks, checkout, download,
# watch, clone, ls, get, show, log(s), verify; subcommands browse, search, status; any call with --help/-h,
# unless the word before it is a flag that may take it as its value (`gh pr merge 5 --subject -h` merges, #4247);
# `gh api` with GET/HEAD or no method and no -f/-F/--field/--raw-field/--input (gh itself sends GET then,
# whatever the endpoint: "The default HTTP request method is GET normally and POST if any parameters were
# added", gh api --help). The subcommand is the first word that is a real gh command, so a stray flag
# value before it is skipped. The bot token is minted only for repos in ORION_GITHUB_APP_REPOS (default
# junebug-junie/Orion-Sapienform); any other repo runs as Juniper for reads and is refused for writes. `gh api` with -f/-F counts as a write (gh sends it as POST), so a read-only
# graphql query also needs the token. Reads warn and run as Juniper.
# To write as Juniper on purpose: ORION_GH_AS_USER=1 gh ...
#
# Read-only turns: with ORION_GH_READ_ONLY=1 (set by orion/harness/fcc_motor.py for session round-up turns,
# #4141) anything not known to be a read exits 3, whatever token is set. The Bash hook
# (orion/fcc/mesh_edge_hook.py --gh-read-only) reads only the command text, so a gh call it cannot see (a script
# Orion wrote, `G=gh; $G pr comment`) is caught here instead (Orion, #4141 r2 Q4). One more layer, not a seal: a
# turn can still call gh.real by a path built at run time, drop the switch (`env -u ORION_GH_READ_ONLY`), or send raw
# HTTP with the token. The guarded risk is an accidental duplicate write on a resend, not a turn that means to write.
#
# No-merge turns: with ORION_GH_NO_MERGE=1 (set by orion/harness/fcc_motor.py for Orion's fix turns on their own pull
# requests, PR #6041) the shim refuses `gh pr merge` and the `gh api` calls that merge, whatever token is set. Every other
# write goes through. Only Juniper merges. A slip is what it stops: gh.real, `env -u`, and raw HTTP still get past
# it.
#
# Host-only env keys (read on the host or in the shell that runs gh; NOT service .env keys, so they are
# not in any .env_example and the env-sync checks do not cover them; all optional):
#   ORION_GH_AS_USER=1      run as Juniper's login (off switch)
#   ORION_GH_READ_ONLY=1    refuse every gh call that is not a known read (set per turn by Orion's harness)
#   ORION_GH_NO_MERGE=1     refuse every gh call that merges a pull request (set per turn by Orion's harness)
#   ORION_GH_BOT_PYTHON     interpreter tried first for the token script
#   ORION_GH_BOT_SCRIPT     token script path (default ~/.orion/github-app/github_app_bot.py)
#   ORION_REAL_GH           real gh binary (default ~/.local/bin/gh.real, else gh.real beside this shim)
#   ORION_GITHUB_APP_REPO   repo to mint for (default: -R, else the git origin remote)
#   ORION_GITHUB_APP_REPOS  allowlist of repos that get a bot token (default in code: this repo, intended)
#   ORION_PR_SEND_MAX_AGE_S (hooks, not the shim) how young a PR seen in output must be to be sent
#
# The token script needs PyJWT only when it mints a new token. The shim tries ORION_GH_BOT_PYTHON, then
# python3 on PATH, then /usr/bin/python3 and /usr/local/bin/python3. It moves to the next one only when
# a Python cannot run the script or lacks PyJWT (exit 3, 126, 127).
REAL="${ORION_REAL_GH:-$HOME/.local/bin/gh.real}"
if [ -z "$ORION_REAL_GH" ] && ! { [ -f "$REAL" ] && [ -x "$REAL" ]; } && [ -f "$(dirname "$0")/gh.real" ] \
    && [ -x "$(dirname "$0")/gh.real" ]; then
  # Orion's containers (Hub, harness-governor) bind-mount this shim as /usr/local/bin/gh and the host's real
  # binary beside it as /usr/local/bin/gh.real; their HOME (/root) has no ~/.local/bin (issue #4113).
  REAL="$(dirname "$0")/gh.real"
fi
BOT_SCRIPT="${ORION_GH_BOT_SCRIPT:-$HOME/.orion/github-app/github_app_bot.py}"
BOT=""
if [ "$CLAUDECODE" = "1" ] && [ -z "$ORION_GH_AS_USER" ] && [ -z "$GH_TOKEN" ] && [ -z "$GITHUB_TOKEN" ]; then BOT=1; fi
if [ -n "$BOT" ] || [ "$ORION_GH_READ_ONLY" = "1" ] || [ "$ORION_GH_NO_MERGE" = "1" ]; then
  SUB=""; VERB=""; REPO=""; METHOD=""; FIELDS=""; PREV=""; HELP=""; UNKNOWN=""; LAST=""
  for a in "$@"; do
    BEFORE="$LAST"; LAST="$a"
    if [ -n "$PREV" ]; then
      case "$PREV" in -R|--repo) REPO="$a" ;; -X|--method) METHOD="$a" ;; esac
      PREV=""; continue
    fi
    case "$a" in
      --) break ;;
      -h|--help)
        # After a flag with no "=", -h may be that flag's VALUE, and gh then does the real write (#4247). The shim
        # does not know which of gh's flags take a value, so it does not call that help: a write stays a write.
        case "$BEFORE" in -*=*) HELP=1 ;; -*) ;; *) HELP=1 ;; esac ;;
      -R|--repo|-X|--method) PREV="$a" ;;
      # Flags whose value is a separate word: skip the value so it is never read as the subcommand or verb.
      -H|--header|--hostname|-q|--jq|-t|--template|-p|--preview|-L|--limit|--json|--cache) PREV="$a" ;;
      -f|-F|--field|--raw-field|--input) FIELDS=1; PREV="$a" ;;
      --repo=*) REPO="${a#--repo=}" ;;
      --method=*) METHOD="${a#--method=}" ;;
      -X?*) METHOD="${a#-X}" ;;
      -f?*|-F?*|--field=*|--raw-field=*|--input=*) FIELDS=1 ;;
      -*) ;;
      *)
        if [ -z "$SUB" ]; then
          case "$a" in
            # gh's built-in aliases map to their real command (gh alias list: co -> pr checkout).
            co) SUB="pr"; VERB="checkout" ;;
            # Every top-level gh command. tests/test_gh_shim.py checks this list against `gh help`.
            pr|issue|api|repo|release|run|workflow|label|gist|search|browse|status|cache|variable|secret|project|\
            auth|config|extension|alias|ssh-key|gpg-key|codespace|org|ruleset|attestation|completion|help|\
            version|agent-task|preview|copilot) SUB="$a" ;;
            *) UNKNOWN=1 ;;   # not a gh command: a stray flag's value (or an extension or alias); keep looking
          esac
        elif [ -z "$VERB" ]; then VERB="$a"; fi ;;
    esac
  done
  WRITE=""
  [ -n "$HELP" ] && SUB="help"   # gh prints help and calls no API
  case "$SUB" in
    api)
      case "$METHOD" in
        "") [ -n "$FIELDS" ] && WRITE=1 ;;
        GET|get|Get|HEAD|head) ;;
        *) WRITE=1 ;;
      esac ;;
    browse|search|status) ;;
    label) [ "$VERB" = list ] || WRITE=1 ;;   # `gh label clone` copies labels INTO this repo: a write
    *)
      case "$VERB" in
        list|view|status|diff|checks|checkout|download|watch|clone|ls|get|show|log|logs|verify|"") ;;
        *) WRITE=1 ;;
      esac ;;
  esac
  # Read-only: a call whose subcommand is not a gh command (an installed extension, a user alias) is not known to be
  # a read either.
  if [ "$ORION_GH_READ_ONLY" = "1" ] && [ -z "$SUB" ] && [ -n "$UNKNOWN" ]; then WRITE=1; fi
  if [ "$ORION_GH_READ_ONLY" = "1" ] && [ -n "$WRITE" ]; then
    echo "gh shim: REFUSED \"gh $SUB ${VERB:-(fields)}\": this turn is read-only on GitHub (ORION_GH_READ_ONLY=1). Hub posts your answer; put what you want to say in your reply." >&2
    exit 3
  fi
  if [ "$ORION_GH_NO_MERGE" = "1" ]; then
    MERGE=""
    [ "$SUB $VERB" = "pr merge" ] && MERGE=1
    if [ "$SUB" = "api" ] && [ -n "$WRITE" ]; then
      # Only the endpoint counts: a comment's text may say "merge". A write to main's ref moves main without a review.
      case "$VERB" in
        */merge|*/merge/|*/merge\?*|*/merges|*/merges/|*/merges\?*|*/git/refs/heads/main) MERGE=1 ;;
        # `mergeable` in a query is a read. A query in a file cannot be seen here, so it is refused.
        graphql|/graphql) for a in "$@"; do
            case "$a" in
              *mergePullRequest*|*mergeBranch*|*enablePullRequestAutoMerge*|*enqueuePullRequest*|--input|--input=*|*query=@*) MERGE=1 ;;
            esac
          done ;;
      esac
    fi
    if [ -n "$MERGE" ]; then
      echo "gh shim: REFUSED \"gh $SUB $VERB\": this turn may not merge a pull request (ORION_GH_NO_MERGE=1). Only Juniper merges. Say in your reply that it is ready." >&2
      exit 3
    fi
  fi
  [ -n "$BOT" ] && case "$SUB" in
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
      elif [ -n "$WRITE" ]; then
        echo "gh shim: REFUSED \"gh $SUB ${VERB:-(fields)}\": no bot token ($WHY), and this write would run as Juniper's login. Fix: python3 $BOT_SCRIPT token. To write as Juniper on purpose: ORION_GH_AS_USER=1 gh ..." >&2
        exit 3
      else
        echo "gh shim: WARNING could not get a bot token ($WHY); this read runs as Juniper's login. Fix: python3 $BOT_SCRIPT token" >&2
      fi ;;
  esac
fi
if ! { [ -f "$REAL" ] && [ -x "$REAL" ]; }; then
  echo "gh shim: no real gh binary at $REAL (nor $(dirname "$0")/gh.real). Install it: scripts/install_gh_shim.sh, or set ORION_REAL_GH." >&2
  exit 127
fi
exec "$REAL" "$@"
