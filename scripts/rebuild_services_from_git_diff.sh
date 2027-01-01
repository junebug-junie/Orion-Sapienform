#!/usr/bin/env bash
# Before editing or running: read .agents/wiki/deployments.md (deploy gates, migration auto-apply, sandbox sync, locks, kill switches).
# Rebuild only docker-compose services affected by recent git changes.
#
# Intended for post-merge (git pull) opt-in automation and manual operator use.
# Does NOT run the full mesh-utilities/common/up_all_services_batched.sh sweep.
#
# Usage:
#   scripts/rebuild_services_from_git_diff.sh [--dry-run] [--base REF] [--list-only]
#   scripts/rebuild_services_from_git_diff.sh --services "svc ..." [--recreate "svc ..."]
#
# --services skips the git-diff planner and rebuilds exactly the named stacks,
# with the same per-stack rules. It is the command a failed or interrupted run
# prints to finish what it left undone. It first applies the migrations and the
# service grants the deploy gate would refuse those stacks for, like a pull.
#
# Requires:
#   - python3
#   - scripts/safe_docker_build.sh (honours worktree/shared-checkout policy)
#   - docker compose + per-service .env files for services being rebuilt
#
# Opt-in post-merge hook: set ORION_POST_MERGE_REBUILD=1 or create
#   .orion/post-merge-rebuild-enabled
# at repo root (see scripts/git_hooks/post-merge).
# Every compose step is logged (start/end/exit code) to $ORION_REBUILD_LOG,
# default ~/.orion/post_pull_rebuild.log.
# Each completed run records its head and failed services in
# post_pull_deployed_head (next to the log; ORION_REBUILD_STATE overrides). The
# next run plans from that head when an earlier pull's rebuild never finished,
# and retries the failed services (#3704).
#
# After a successful deploy run, Orion's FCC sandbox (/mnt/orion-fcc/repo) is
# reset to origin/main (scripts/sync_fcc_sandbox_after_deploy.sh; one
# SANDBOX_SYNC line in the log). Kill switch: ORION_POST_PULL_SANDBOX_SYNC=0.

set -e

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO_ROOT"

DRY_RUN=0
LIST_ONLY=0
BASE_REF=""
ONLY_SERVICES=""
ONLY_RECREATE=""

while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            ;;
        --list-only)
            LIST_ONLY=1
            ;;
        --base)
            shift
            BASE_REF="${1:-}"
            if [ -z "$BASE_REF" ]; then
                echo "rebuild_services_from_git_diff.sh: --base requires a ref" >&2
                exit 2
            fi
            ;;
        --services|--recreate)
            opt="$1"
            shift
            case "${1:-}" in
                ""|-*)
                    echo "rebuild_services_from_git_diff.sh: $opt requires a service list" >&2
                    exit 2
                    ;;
            esac
            for _svc in $1; do
                if ! printf '%s' "$_svc" | grep -Eq '^[a-z0-9][a-z0-9_-]*$' || [ ! -d "$REPO_ROOT/services/$_svc" ]; then
                    echo "rebuild_services_from_git_diff.sh: $opt: unknown service: $_svc" >&2
                    exit 2
                fi
            done
            if [ "$opt" = "--services" ]; then
                ONLY_SERVICES="$1"
            else
                ONLY_RECREATE="$1"
            fi
            ;;
        -h|--help)
            sed -n '2,30p' "$0"
            exit 0
            ;;
        *)
            echo "rebuild_services_from_git_diff.sh: unknown argument: $1" >&2
            exit 2
            ;;
    esac
    shift
done

if ! command -v python3 >/dev/null 2>&1; then
    echo "rebuild_services_from_git_diff.sh: python3 not found" >&2
    exit 2
fi

PY="$REPO_ROOT/scripts/rebuild_affected_services.py"
if [ ! -f "$PY" ]; then
    echo "rebuild_services_from_git_diff.sh: missing $PY" >&2
    exit 2
fi

# Run log: one line per compose step (start, end, exit code), appended to
# $ORION_REBUILD_LOG (default ~/.orion/post_pull_rebuild.log). The post-merge
# hook's output only reaches the terminal that ran `git pull`, and docker keeps
# about a minute of events here, so without this file nobody can tell later
# whether a pull's rebuild recreated a container, failed, or was still running.
# 2026-10-16: orion-vision-retina-walkway looked "not recreated" at 18:56; the
# hook's step was in fact mid-recreate (old container inside its 30 s
# stop_grace_period), and a manual --force-recreate raced it. Best effort:
# a log write never fails the rebuild.
REBUILD_LOG="${ORION_REBUILD_LOG:-${HOME:-/tmp}/.orion/post_pull_rebuild.log}"
REBUILD_HEAD=$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)
rebuild_log() {
    (
        mkdir -p "$(dirname "$REBUILD_LOG")" &&
            printf '%s pid=%s head=%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$$" "$REBUILD_HEAD" "$*" >>"$REBUILD_LOG"
    ) 2>/dev/null || true
}


# A Claude session needs Juniper's yes (scripts/hooks/deploy_permission_gate.py shows the prompt and
# requires ORION_DEPLOY_ASK). Missing here = nobody asked. Nothing is lost: the deploy state file
# still holds the last deployed head, so the next permitted run includes these commits. A terminal means
# a person typed it (a tmux started by a Claude session passes CLAUDECODE on to Juniper's own shell).
if [ -n "${CLAUDECODE:-}" ] && [ -z "${ORION_DEPLOY_ASK:-}" ] && [ ! -t 0 ] && [ ! -t 1 ] && [ ! -t 2 ] && [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ]; then
    rebuild_log "REFUSED reason=claude_session_without_permission session=${CLAUDE_CODE_SESSION_ID:-unknown}"
    echo "rebuild_services_from_git_diff.sh: REFUSING to rebuild: this is a Claude session and Juniper was not asked. No service was touched." >&2
    echo "Claude: tell Juniper what this restarts, then run it directly:" >&2
    echo "  ORION_DEPLOY_ASK=\"<which services, what stops, how long>\" $REPO_ROOT/scripts/rebuild_services_from_git_diff.sh" >&2
    echo "If origin/main has moved since, use git pull with the same prefix instead; it includes these commits." >&2
    echo "If nobody is at the keyboard, leave it undone and say so on the pull request or on an issue labelled needs-juniper." >&2
    python3 "$REPO_ROOT/scripts/hooks/deploy_permission_gate.py" --record-refusal "rebuild_services_from_git_diff.sh (post-pull rebuild)" 2>/dev/null || true
    exit 1
fi
# The variable is set, but only the hook turns it into a question. No hook = nobody asked.
if [ -n "${CLAUDECODE:-}" ] && [ -n "${ORION_DEPLOY_ASK:-}" ] && [ ! -t 0 ] && [ ! -t 1 ] && [ ! -t 2 ] && [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ] &&
    ! python3 "$REPO_ROOT/scripts/install_deploy_permission_gate.py" --registered 2>/dev/null; then
    rebuild_log "REFUSED reason=permission_hook_not_installed session=${CLAUDE_CODE_SESSION_ID:-unknown}"
    echo "rebuild_services_from_git_diff.sh: REFUSING to rebuild: the hook that asks Juniper is not installed for this account, so nobody was asked. No service was touched." >&2
    echo "Claude: leave it undone and tell Juniper. The fix is python3 scripts/install_deploy_permission_gate.py; a deploy from Juniper's own terminal also installs it." >&2
    python3 "$REPO_ROOT/scripts/hooks/deploy_permission_gate.py" --record-refusal "rebuild_services_from_git_diff.sh (no hook installed)" 2>/dev/null || true
    exit 1
fi

# Judge every `up` of this run against the commit the run started on, not
# against an origin/main that a PR merge moves mid-run (2026-10-20: one merge
# refused 55 remaining services). safe_docker_build.sh still refuses a main
# that moved, is ahead of, or diverged from origin/main. Pin only when the run
# STARTS in sync with origin/main: a run started on an already-stale main stays
# unpinned, so the wrapper refuses it exactly as before.
# "Starts" means before the lock wait (#3880, 2026-11-25 00:42Z: four PRs merged
# while a pull waited 4 min for the lock; the pin, then taken after the wait, saw
# a stale main and the run refused all 13 services and its migration).
in_sync_head() {
    git -C "$REPO_ROOT" fetch --quiet origin main 2>/dev/null || return 0
    _h=$(git -C "$REPO_ROOT" rev-parse --verify HEAD 2>/dev/null || true)
    _o=$(git -C "$REPO_ROOT" rev-parse --verify origin/main 2>/dev/null || true)
    if [ -n "$_h" ] && [ "$_h" = "$_o" ]; then
        printf '%s' "$_h"
    fi
}
ORION_DEPLOY_PINNED_HEAD=""
PIN_HEAD_BEFORE_WAIT=""
if [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ]; then
    ORION_DEPLOY_PINNED_HEAD="$(in_sync_head)"
    PIN_HEAD_BEFORE_WAIT=$(git -C "$REPO_ROOT" rev-parse --verify HEAD 2>/dev/null || true)
fi

# One deploy run at a time (2026-11-18 05:10Z: a pull landed mid-run, its own run
# planned nothing while the first run's remaining `up`s were refused). A second
# real run waits here for the first to finish (bounded by
# ORION_REBUILD_LOCK_WAIT_S, default 7200 s; on timeout it logs LOCK_TIMEOUT and
# runs anyway, as before this lock). Dry-run and --list-only never wait. The
# lock file sits next to the run log.
# fd 9 holds the lock: any child that outlives this script (a detached
# background process) must close it with 9>&- or it holds the lock forever.
REBUILD_LOCK="${ORION_REBUILD_LOCK:-$(dirname "$REBUILD_LOG")/post_pull_rebuild.lock}"
LOCK_TIMED_OUT=0
if [ "$DRY_RUN" = "1" ] || [ "$LIST_ONLY" = "1" ] || ! command -v flock >/dev/null 2>&1; then
    :
elif ! { mkdir -p "$(dirname "$REBUILD_LOCK")" && exec 9>>"$REBUILD_LOCK"; } 2>/dev/null; then
    rebuild_log "LOCK_UNAVAILABLE lock=$REBUILD_LOCK (cannot open; running without the lock)"
else
    if ! flock -n 9; then
        echo "rebuild_services_from_git_diff.sh: another rebuild run holds $REBUILD_LOCK; waiting for it (max ${ORION_REBUILD_LOCK_WAIT_S:-7200}s)"
        rebuild_log "LOCK_WAIT lock=$REBUILD_LOCK"
        if flock -w "${ORION_REBUILD_LOCK_WAIT_S:-7200}" 9; then
            rebuild_log "LOCK_ACQUIRED"
        else
            echo "rebuild_services_from_git_diff.sh: lock wait timed out; running anyway" >&2
            rebuild_log "LOCK_TIMEOUT wait_s=${ORION_REBUILD_LOCK_WAIT_S:-7200}"
            LOCK_TIMED_OUT=1
        fi
        # main may have moved while we waited.
        REBUILD_HEAD=$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)
    fi
fi

# The pin is taken before the lock wait (above). Re-judge from now when main
# itself moved while we waited (a later pull), or when there is no pin yet (the
# fetch before the wait failed, or main was behind): a main that was stale before
# the wait cannot become in sync without HEAD moving, so this never pins a stale main.
if [ -n "${PIN_HEAD_BEFORE_WAIT:-}" ]; then
    _now_head=$(git -C "$REPO_ROOT" rev-parse --verify HEAD 2>/dev/null || true)
    if [ "$_now_head" != "$PIN_HEAD_BEFORE_WAIT" ] || [ -z "$ORION_DEPLOY_PINNED_HEAD" ]; then
        ORION_DEPLOY_PINNED_HEAD="$(in_sync_head)"
    fi
fi
export ORION_DEPLOY_PINNED_HEAD

# Deploy state (#3704). The planner's default base is the previous pull
# (ORIG_HEAD), so a pull whose rebuild never ran lost its services for good
# (2026-11-18 02:28Z: the `git pull` was interrupted 3 s after the fast-forward,
# before the post-merge rebuild wrote its RUN line; the next pull diffed only
# its own commits and orion-prediction/orion-mind stayed on old containers).
# Every completed planner run in the primary checkout records two lines:
#   <head this run planned to>
#   pending=<services that FAILED in that run>
# The next run (1) plans from the recorded head when it is a strict ancestor of
# the default base -- a run that never finished, so the diff only ever widens --
# and (2) adds the pending services to its plan, so a failed stack is retried
# without re-planning everything since. A --services run that deploys a pending
# service clears it. No file, an unknown commit, or a non-ancestor: the default
# base and no extra services, exactly as before.
DEPLOYED_STATE="${ORION_REBUILD_STATE:-$(dirname "$REBUILD_LOG")/post_pull_deployed_head}"
STATE_HEAD=""
STATE_PENDING=""
if [ -f "$DEPLOYED_STATE" ]; then
    STATE_HEAD=$(head -n 1 "$DEPLOYED_STATE" 2>/dev/null | tr -d '[:space:]') || STATE_HEAD=""
    STATE_PENDING=$(sed -n 's/^pending=//p' "$DEPLOYED_STATE" 2>/dev/null | head -n 1) || STATE_PENDING=""
    if ! STATE_HEAD=$(git -C "$REPO_ROOT" rev-parse -q --verify "${STATE_HEAD:-none}^{commit}" 2>/dev/null); then
        STATE_HEAD=""
        STATE_PENDING=""
    fi
    _valid=""
    for _svc in $STATE_PENDING; do
        if printf '%s' "$_svc" | grep -Eq '^[a-z0-9][a-z0-9_-]*$' && [ -d "$REPO_ROOT/services/$_svc" ]; then
            _valid="$_valid $_svc"
        fi
    done
    STATE_PENDING="${_valid# }"
fi
PLAN_BASE=""
if [ -z "$BASE_REF" ] && [ -z "$ONLY_SERVICES" ] && [ -n "$STATE_HEAD" ]; then
    _default_base=""
    for _cand in ORIG_HEAD MERGE_HEAD 'HEAD@{1}' 'HEAD~1'; do
        if _default_base=$(git -C "$REPO_ROOT" rev-parse -q --verify "$_cand^{commit}" 2>/dev/null); then
            break
        fi
        _default_base=""
    done
    if [ -n "$_default_base" ] && [ "$STATE_HEAD" != "$_default_base" ] &&
        git -C "$REPO_ROOT" merge-base --is-ancestor "$STATE_HEAD" "$_default_base" 2>/dev/null; then
        PLAN_BASE="$STATE_HEAD"
        echo "rebuild_services_from_git_diff.sh: last planned head ${STATE_HEAD:0:9} is older than the default base ${_default_base:0:9}: an earlier pull's rebuild never finished; planning from ${STATE_HEAD:0:9}"
        if [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ]; then
            rebuild_log "CATCHUP from=${STATE_HEAD:0:9} default_base=${_default_base:0:9} state=$DEPLOYED_STATE"
        fi
    fi
fi

LOG_BASE="${BASE_REF:-default}"
if [ -n "$PLAN_BASE" ]; then
    LOG_BASE="deployed:${PLAN_BASE:0:9}"
fi

# record_deploy_state: after a completed (DONE or NOTHING) run. Only from the
# primary checkout (a linked worktree's run must not hide a missed pull), only
# when pinned (an unpinned run's deploys were refused), never on dry-run,
# --list-only or --base. A planner run records its pinned head + its FAILED
# services, never moving the head backwards. A --services run keeps the head
# and drops the services it deployed from pending.
record_deploy_state() {
    [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ] && [ -z "$BASE_REF" ] || return 0
    [ -n "$ORION_DEPLOY_PINNED_HEAD" ] || return 0
    local git_dir common_dir new_head new_pending tmp _svc
    git_dir=$(cd "$REPO_ROOT" && git rev-parse --path-format=absolute --git-dir 2>/dev/null) || return 0
    common_dir=$(cd "$REPO_ROOT" && git rev-parse --path-format=absolute --git-common-dir 2>/dev/null) || return 0
    [ "$git_dir" = "$common_dir" ] || return 0
    if [ -n "$ONLY_SERVICES" ]; then
        [ -n "$STATE_HEAD" ] || return 0
        new_head="$STATE_HEAD"
        new_pending=""
        for _svc in $STATE_PENDING; do
            if ! printf '%s\n' $ONLY_SERVICES | grep -qx "$_svc" ||
                printf '%s\n' $FAILED | grep -qx "$_svc"; then
                new_pending="$new_pending $_svc"
            fi
        done
    else
        if [ -n "$STATE_HEAD" ] &&
            ! git -C "$REPO_ROOT" merge-base --is-ancestor "$STATE_HEAD" "$ORION_DEPLOY_PINNED_HEAD" 2>/dev/null; then
            return 0
        fi
        new_head="$ORION_DEPLOY_PINNED_HEAD"
        new_pending=$(printf '%s\n' $FAILED | awk 'NF && !seen[$0]++' | tr '\n' ' ')
    fi
    new_pending=$(printf '%s' "$new_pending" | xargs 2>/dev/null) || new_pending=""
    tmp="$DEPLOYED_STATE.tmp.$$"
    (
        mkdir -p "$(dirname "$DEPLOYED_STATE")" &&
            printf '%s\npending=%s\n' "$new_head" "$new_pending" >"$tmp" && mv -f "$tmp" "$DEPLOYED_STATE"
    ) 2>/dev/null || rm -f "$tmp" 2>/dev/null || true
}

if [ -n "$BASE_REF" ]; then
    set -- --base "$BASE_REF"
elif [ -n "$PLAN_BASE" ]; then
    set -- --base "$PLAN_BASE"
else
    set --
fi
if [ -n "$ONLY_SERVICES" ] && [ -n "$BASE_REF" ]; then
    echo "rebuild_services_from_git_diff.sh: --services and --base do not combine" >&2
    exit 2
fi
if [ -n "$ONLY_RECREATE" ] && [ -z "$ONLY_SERVICES" ]; then
    echo "rebuild_services_from_git_diff.sh: --recreate needs --services" >&2
    exit 2
fi
for _svc in $ONLY_RECREATE; do
    if ! printf '%s\n' $ONLY_SERVICES | grep -qx "$_svc"; then
        echo "rebuild_services_from_git_diff.sh: --recreate $_svc is not in --services" >&2
        exit 2
    fi
done

# A run killed by SIGKILL cannot write its own ABORT line (no trap runs). Say
# so at the start of the next run, once: the step in flight, the services
# never rebuilt, and the command that finishes them (scripts/check_rebuild_log.py
# appends a DIED line so the same run is not reported twice). Never fails the run.
# Skipped after LOCK_TIMEOUT: the run holding the lock is still alive.
if [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ] && [ "$LOCK_TIMED_OUT" != "1" ] &&
    [ -f "$REPO_ROOT/scripts/check_rebuild_log.py" ]; then
    ORION_REBUILD_LOG="$REBUILD_LOG" python3 "$REPO_ROOT/scripts/check_rebuild_log.py" --mark </dev/null || true
fi

# --plan prints "<service>\t<build|recreate>". recreate = a changed repo path
# is bind-mounted into the service's containers, so an unchanged image would
# not recreate them (and a single-file mount keeps the old inode) -- those
# get --force-recreate below.
TESTS_ONLY=""
if [ -n "$ONLY_SERVICES" ]; then
    PLAN=$(for _svc in $ONLY_SERVICES; do
        if printf '%s\n' $ONLY_RECREATE | grep -qx "$_svc"; then
            printf '%s\trecreate\n' "$_svc"
        else
            printf '%s\tbuild\n' "$_svc"
        fi
    done)
    PY_RC=0
else
    _tests_only=$(mktemp 2>/dev/null) || _tests_only=""
    set +e
    PLAN=$(ORION_PLAN_TESTS_ONLY_FILE="$_tests_only" python3 "$PY" --plan "$@")
    PY_RC=$?
    set -e
    if [ -n "$_tests_only" ]; then
        TESTS_ONLY=$(cat "$_tests_only" 2>/dev/null) || TESTS_ONLY=""
        rm -f "$_tests_only"
    fi
fi
if [ "$PY_RC" -ne 0 ]; then
    if [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ]; then
        rebuild_log "PLANNER_FAILED rc=$PY_RC base=$LOG_BASE"
    fi
    exit "$PY_RC"
fi
# Services that failed in the last recorded run are retried with this one.
if [ -z "$ONLY_SERVICES" ] && [ -z "$BASE_REF" ] && [ -n "$STATE_PENDING" ]; then
    _added=""
    for _svc in $STATE_PENDING; do
        if ! printf '%s\n' "$PLAN" | awk -F'\t' '{print $1}' | grep -qx "$_svc"; then
            PLAN="$PLAN
$_svc	build"
            _added="$_added $_svc"
        fi
    done
    if [ -n "$_added" ]; then
        echo "rebuild_services_from_git_diff.sh: retrying services that failed in the last run:$_added"
        if [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ]; then
            rebuild_log "PENDING_RETRY services=${_added# }"
        fi
        # The planner ordered only its own services. A retried predecessor added at the end would start after its
        # dependents, and nothing would hold them (PR #5689). Fail closed: an unordered plan is not run.
        set +e
        # shellcheck disable=SC2046
        _order=$(python3 "$PY" --start-order $(printf '%s\n' "$PLAN" | awk -F'\t' 'NF {print $1}'))
        PY_RC=$?
        set -e
        if [ "$PY_RC" -ne 0 ] || [ -z "$_order" ]; then
            echo "rebuild_services_from_git_diff.sh: could not order the retried services; nothing started" >&2
            if [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ]; then
                rebuild_log "PLANNER_FAILED rc=$PY_RC base=$LOG_BASE step=start-order"
            fi
            exit 1
        fi
        PLAN=$(for _svc in $_order; do printf '%s\n' "$PLAN" | awk -F'\t' -v s="$_svc" '$1 == s'; done)
    fi
fi
SERVICES=$(printf '%s\n' "$PLAN" | awk -F'\t' 'NF {print $1}')
RECREATE=$(printf '%s\n' "$PLAN" | awk -F'\t' '$2 == "recreate" {print $1}')

# cortex-exec and cortex-orch are coupled at runtime, not just by the
# import-graph classifier above: cortex-exec's verb_adapters.py (via app/orch_paths.py) round-trips
# CortexClientRequest calls through cortex-orch (verb resolution + verb
# activation live there), so a cortex-exec change can require an orch
# rebuild even when the affected-services classifier -- which walks .py
# import statements -- doesn't happen to attribute the changed path to
# orch (verb YAML/prompt-template changes under orion/cognition/ are the
# concrete case: they carry no Python import statement of their own to
# scan). Confirmed live 2026-09-04: a cortex-exec-only rebuild shipped a
# new verb, orch's stale image never learned about it, and the verb
# resolved as inactive on the live bus until orch was rebuilt by hand.
# So: whenever cortex-exec is rebuilt, always rebuild cortex-orch too,
# regardless of what the classifier attributed to orch on its own.
CORTEX_EXEC_SVC="orion-cortex-exec"
CORTEX_ORCH_SVC="orion-cortex-orch"
if printf '%s\n' $SERVICES | grep -qx "$CORTEX_EXEC_SVC" 2>/dev/null; then
    if ! printf '%s\n' $SERVICES | grep -qx "$CORTEX_ORCH_SVC" 2>/dev/null; then
        echo "rebuild_services_from_git_diff.sh: $CORTEX_EXEC_SVC is affected -- adding $CORTEX_ORCH_SVC (coupled at runtime, see script comment)"
        SERVICES="$SERVICES
$CORTEX_ORCH_SVC"
    fi
fi

# A dirty checkout refuses every `up` of this run, one by one, and the migration step too (safe_docker_build.sh and
# apply_post_pull_migrations.py share the rule). Ask once, before anything starts (#5256, 2026-12-16 09:54Z: one
# empty untracked file named python3 refused 22 services, and the log said only "rc=1"). The deploy state is not
# recorded, so the next run plans these commits again. scripts/check_rebuild_log.py reports it at session start.
if [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ]; then
    # New, untracked files under docs/superpowers/ do not count (2026-12-24: one stub evidence file stopped 38
    # services). They are named here and in the log (-uall: each file, not its folder). An edited tracked doc still stops the run.
    STATUS=$(git -C "$REPO_ROOT" status --porcelain -uall 2>/dev/null) || STATUS="!! git status failed"
    DIRTY=$(printf '%s\n' "$STATUS" | grep -vE '^\?\? "?docs/superpowers/' || true)
    STRAY_DOCS=$(printf '%s\n' "$STATUS" | grep -E '^\?\? "?docs/superpowers/' || true)
    if [ -n "$STRAY_DOCS" ]; then
        rebuild_log "STRAY_DOCS count=$(printf '%s\n' "$STRAY_DOCS" | wc -l) files=$(printf '%s\n' "$STRAY_DOCS" | head -n 10 | cut -c4- | paste -sd, -)"
        echo "rebuild_services_from_git_diff.sh: untracked docs file(s) in this checkout, not a reason to stop. Commit, move or remove them:" >&2
        printf '%s\n' "$STRAY_DOCS" | head -n 10 | sed 's/^/  /' >&2
    fi
    if [ -n "$DIRTY" ]; then
        STOPPED=$(printf '%s\n' $SERVICES | paste -sd' ' -)
        STOPPED_MIGRATIONS=""
        if [ -z "$ONLY_SERVICES" ]; then
            STOPPED_MIGRATIONS=$(python3 "$PY" --migrations "$@" 2>/dev/null) || STOPPED_MIGRATIONS=""
        fi
        if [ -n "${STOPPED// }" ] || [ -n "${STOPPED_MIGRATIONS//[$'\n\r\t ']}" ]; then
            STOPPED_FINISH="scripts/rebuild_services_from_git_diff.sh${BASE_REF:+ --base $BASE_REF}${ONLY_SERVICES:+ --services '$STOPPED'}${ONLY_RECREATE:+ --recreate '$ONLY_RECREATE'}"
            rebuild_log "REFUSED reason=dirty_main services=$STOPPED migrations=$(printf '%s\n' $STOPPED_MIGRATIONS | grep -c '\.sql$' || true) files=$(printf '%s\n' "$DIRTY" | head -n 10 | cut -c4- | paste -sd, -) finish=$STOPPED_FINISH"
            {
                echo "rebuild_services_from_git_diff.sh: STOPPED before the first service: this checkout is not clean, so every deploy would be refused."
                printf '%s\n' "$DIRTY" | head -n 10 | sed 's/^/  /'
                echo "The code is pulled; nothing was rebuilt and no migration was applied. Not rebuilt: ${STOPPED:-no service (a migration waits)}"
                echo "Commit, move or remove those files, then run: $STOPPED_FINISH"
            } >&2
            exit 1
        fi
    fi
fi

# Hand-written SQL migrations changed in this pull. They never rebuild
# anything (2026-10-15: a migration-only pull recreated orion-athena-sql-db,
# an unclean Postgres restart under the whole fleet). Their consumers stay
# refused by safe_docker_build.sh's migration gate until applied, so BEFORE any
# rebuild, scripts/apply_post_pull_migrations.py applies the ones that are
# NOT APPLIED and safe (every statement on an additive-DDL allowlist, valid
# REQUIRED-BY header, not rollback/DESTRUCTIVE), in landing order with
# lock_timeout=10s, only from the clean primary main checkout synced with
# origin/main; a file that fails or needs a human holds the later files that
# depend on it. Kill switch:
# ORION_POST_PULL_APPLY_MIGRATIONS=0. Then the read-only report shows the live
# verdict and the manual command for anything still unapplied. Only on a host
# whose service list includes orion-sql-db (the classifier lists none on circe).
#
# A running backup (2026-10-17: nightly pg_dump held locks ~45 min, the apply
# hit lock_timeout, hub and sql-writer stayed refused until applied by hand):
# this first pass runs with --defer-if-backup, so it never waits; the applier
# exits 3 when it deferred files behind a backup. Every rebuild then runs as
# usual (consumers of the deferred files are refused by the deploy gate, the
# rest deploy), and only after that does apply_deferred_migrations wait for
# the backup, apply, and re-run the rebuild of the refused consumers.
#
# The list is the files this pull changed, plus every file the deploy gate would
# refuse a service of this run for (--unapplied-for). Without the second part a
# file that failed in an earlier pull was never tried again, and its service
# stayed refused on every retry (2026-12-23 03:02Z).
APPLY_RC=0
APPLIER=""
MIGRATIONS=""
# Same interpreter lookup as safe_docker_build.sh: the repo venv has
# psycopg2; a linked worktree reaches the main checkout's venv.
CHECK_PY=python3
COMMON_DIR=$(git -C "$REPO_ROOT" rev-parse --git-common-dir 2>/dev/null || true)
case "$COMMON_DIR" in
    ""|/*) ;;
    *) COMMON_DIR="$REPO_ROOT/$COMMON_DIR" ;;
esac
if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    CHECK_PY="$REPO_ROOT/.venv/bin/python"
elif [ -n "$COMMON_DIR" ] && [ -x "$COMMON_DIR/../.venv/bin/python" ]; then
    CHECK_PY="$COMMON_DIR/../.venv/bin/python"
fi

# unapplied_for <services...>: the migration files the deploy gate refuses them
# for. Prints nothing when it cannot tell: the gate itself still refuses.
unapplied_for() {
    [ -f "$REPO_ROOT/scripts/apply_post_pull_migrations.py" ] || return 0
    (cd "$REPO_ROOT" && "$CHECK_PY" scripts/apply_post_pull_migrations.py --unapplied-for "$@" </dev/null 2>/dev/null) || true
}

if [ "$LIST_ONLY" != "1" ]; then
    if [ -z "$ONLY_SERVICES" ]; then
        set +e
        MIGRATIONS=$(python3 "$PY" --migrations "$@" 2>/dev/null)
        set -e
    fi
    if [ -n "${SERVICES//[$'\n\r\t ']}" ]; then
        # shellcheck disable=SC2086
        MIGRATIONS=$(printf '%s\n' $MIGRATIONS $(unapplied_for $SERVICES) | awk 'NF && !seen[$0]++')
    fi
    if [ -n "${MIGRATIONS//[$'\n\r\t ']}" ]; then
        echo "rebuild_services_from_git_diff.sh: hand-written SQL migration(s) changed or still unapplied -- no rebuild runs these; safe ones are applied first, before any rebuild:"
        CHECKER="$REPO_ROOT/scripts/check_sql_migrations_applied.py"
        RAW_APPLY="docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 <"
        APPLIER="$REPO_ROOT/scripts/apply_post_pull_migrations.py"
        if [ -f "$APPLIER" ]; then
            APPLY_ARGS="--defer-if-backup"
            if [ "$DRY_RUN" = "1" ]; then
                APPLY_ARGS="--dry-run"
            fi
            # Never fails the pull: the deploy gate still refuses any service
            # whose migration did not land.
            set +e
            # shellcheck disable=SC2086
            (cd "$REPO_ROOT" && "$CHECK_PY" "$APPLIER" $APPLY_ARGS $MIGRATIONS </dev/null 2>&1)
            APPLY_RC=$?
            set -e
            # One line per run, so an applier that cannot log in is reported at session start
            # (scripts/check_rebuild_log.py). 3 = waiting for a backup; DEFERRED-APPLY logs that pass.
            if [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ]; then
                case "$APPLY_RC" in
                    0) rebuild_log "MIGRATION_APPLY ok" ;;
                    3) rebuild_log "MIGRATION_APPLY deferred" ;;
                    *) rebuild_log "MIGRATION_APPLY failed reason=exit_$APPLY_RC" ;;
                esac
            fi
        else
            APPLIER=""
            rebuild_log "MIGRATION_APPLY failed reason=helper_missing"
        fi
        REPORT_RC=1
        if [ -f "$CHECKER" ]; then
            # One read-only run for every file: required-by, live state, apply
            # command (rollback/DESTRUCTIVE files get none).
            set +e
            # shellcheck disable=SC2086
            REPORT=$(cd "$REPO_ROOT" && "$CHECK_PY" "$CHECKER" --post-pull-report $MIGRATIONS </dev/null 2>&1)
            REPORT_RC=$?
            set -e
            printf '%s\n' "$REPORT"
        fi
        if [ "$REPORT_RC" != "0" ]; then
            echo "  live state: UNKNOWN (scripts/check_sql_migrations_applied.py missing or failed; no answer is not 'applied')"
            for mig_path in $MIGRATIONS; do
                echo "  - $mig_path"
                case "$mig_path" in
                    *_rollback.sql)
                        echo "      rollback file: never applied on deploy"
                        continue
                        ;;
                esac
                echo "      apply only after reading its header (never a *_rollback.sql or -- DESTRUCTIVE file): $RAW_APPLY $mig_path"
            done
        fi
    fi
fi

# Rights a service's database login lacks (2026-12-23: the deploy gate refused
# orion-hub for one missing SELECT). A merge is Juniper's yes for these. It is
# never a yes for orion_readonly, Orion's own read login: the helper refuses it
# and report_readonly_grants only names what waits. Runs after the migrations,
# because a new table must exist first. Never fails the run: the gate decides.
# Sets GRANTED_TO to the services that got a right. Kill switch:
# ORION_POST_PULL_SERVICE_GRANTS=0.
GRANTED_TO=""
apply_service_grants() {
    GRANTED_TO=""
    [ "$LIST_ONLY" != "1" ] && [ -n "${SERVICES//[$'\n\r\t ']}" ] || return 0
    local line helper="$REPO_ROOT/scripts/apply_service_grants.py" dry=""
    if [ "$DRY_RUN" = "1" ]; then
        [ -f "$helper" ] || return 0
        dry="--dry-run"
    elif [ -z "$ORION_DEPLOY_PINNED_HEAD" ]; then
        return 0
    fi
    if [ ! -f "$helper" ]; then
        line="failed reason=helper_missing"
    else
        # stdout is the verdict; what was granted and what was left goes to stderr.
        # shellcheck disable=SC2086
        line=$(cd "$REPO_ROOT" && "$CHECK_PY" "$helper" $dry --services "$(printf '%s ' $SERVICES)" </dev/null) || true
        line=$(printf '%s\n' "$line" | awk 'NF' | tail -n 1)
        [ -n "$line" ] || line="failed reason=helper_printed_nothing"
    fi
    echo "rebuild_services_from_git_diff.sh: SERVICE_GRANTS $line"
    [ "$DRY_RUN" != "1" ] || return 0
    rebuild_log "SERVICE_GRANTS $line"
    GRANTED_TO=$(printf '%s\n' "$line" | tr ' ' '\n' | sed -n 's/^to=//p' | tr ',' ' ')
}
apply_service_grants

# Grant files for orion_readonly that are merged and not live. Printed, and
# counted in the log. A coding session applies them (.agents/wiki/access.md).
report_readonly_grants() {
    [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ] || return 0
    [ -n "$ORION_DEPLOY_PINNED_HEAD" ] && [ -f "$REPO_ROOT/scripts/apply_service_grants.py" ] || return 0
    local report
    report=$(cd "$REPO_ROOT" && "$CHECK_PY" scripts/apply_service_grants.py --readonly-report </dev/null) || true
    [ -n "$report" ] || return 0
    printf '%s\n' "$report"
    rebuild_log "READONLY_GRANTS waiting=$(printf '%s\n' "$report" | grep -c 'apply_orion_readonly_grant.py' || true)"
}

# Second pass for files the first pass deferred behind a running backup: wait
# for it (bounded: ORION_MIGRATION_BACKUP_MAX_WAIT_S, default 90 min), then
# apply. Sets DEFERRED_RAN=1 when the pass got to the files (exit 0, or 1 =
# some file still refused/failed); the caller then retries the refused
# consumers, and the deploy gate re-refuses any whose file did not land.
# Runs after the rebuilds, so nothing else waits -- but the post-merge hook is
# synchronous, so `git pull` itself does not return until this is done.
DEFERRED_RAN=0
apply_deferred_migrations() {
    DEFERRED_RAN=0
    [ "$APPLY_RC" = "3" ] && [ -n "$APPLIER" ] && [ "$DRY_RUN" != "1" ] || return 0
    echo ""
    echo "rebuild_services_from_git_diff.sh: migration(s) were deferred behind a running backup; waiting for it, then applying (Ctrl-C is safe: lock_timeout keeps every apply short; rerun this script or apply by hand later)"
    echo "rebuild_services_from_git_diff.sh: git pull will not return until the backup finishes or ${ORION_MIGRATION_BACKUP_MAX_WAIT_S:-5400}s pass (ORION_MIGRATION_BACKUP_MAX_WAIT_S)" >&2
    rebuild_log "DEFERRED-APPLY start"
    set +e
    # shellcheck disable=SC2086
    (cd "$REPO_ROOT" && "$CHECK_PY" "$APPLIER" $MIGRATIONS </dev/null 2>&1)
    local rc=$?
    set -e
    rebuild_log "DEFERRED-APPLY end rc=$rc"
    if [ "$rc" = "0" ] || [ "$rc" = "1" ]; then
        DEFERRED_RAN=1
        apply_service_grants  # a table that did not exist in the first pass
    fi
    if [ "$rc" != "0" ]; then
        echo "rebuild_services_from_git_diff.sh: deferred migration apply did not finish (exit $rc); consumers of any file still unapplied stay refused by the deploy gate until it is applied" >&2
    fi
}

# Orion's FCC sandbox (/mnt/orion-fcc/repo) after a deploy. Orion's chat turns
# import the sandbox's orion/ first (PYTHONPATH), and before this only a Hub
# browser connect refreshed it, so chatting on in an open tab after a pull ran
# old code (2026-11-04: sandbox at #3107 while #3109 and #3112 were deployed).
# Runs after every successful deploy run (rebuilt or not): the sandbox is
# Orion's copy of the whole repo, not of one image. Mid-turn safety is the
# sync's own turn lock: it never touches the tree while any turn runs. It
# waits up to 2 min (`git pull` waits with it); when a long turn outlasts that
# (2026-11-04: two agent turns held the lock for 40+ min), a detached retry
# waits up to 90 min more and appends its own "SANDBOX_SYNC retry ..." line
# (one pending retry at a time). scripts/sync_fcc_sandbox_after_deploy.sh re-checks the clean
# primary main checkout. Never fails the run. Kill switch:
# ORION_POST_PULL_SANDBOX_SYNC=0.
# Consult source export (2026-11-11): the deployed commit as plain tracked files
# for orion-room-companion's consult rooms (scripts/export_consult_source.py).
# Never fails the run. Kill switch: ORION_POST_PULL_CONSULT_EXPORT=0.
export_consult_source() {
    [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ] || return 0
    [ -n "$ORION_DEPLOY_PINNED_HEAD" ] || return 0
    [ "${ORION_POST_PULL_CONSULT_EXPORT:-1}" != "0" ] || return 0
    local line
    line=$(python3 "$REPO_ROOT/scripts/export_consult_source.py" --repo "$REPO_ROOT" \
        --ref "$ORION_DEPLOY_PINNED_HEAD" --never-fail </dev/null 2>&1 | tail -n 1)
    echo "rebuild_services_from_git_diff.sh: CONSULT_EXPORT $line"
    rebuild_log "CONSULT_EXPORT $line"
}

# Orion's read-only view of substrate_action_outcomes after a deploy (Orion's
# review of #4103, round 3, question 1). The view comes from a grant file that
# is not a migration, so a migration that adds a column leaves the view blind
# to it until someone re-applies the file; on 2026-12-02 nobody did for ~90 min.
# scripts/check_orion_readonly_view_live.py --deploy reads the live view and
# re-applies the grant file only when a column it lists is missing (never when a
# blind column like "arm" shows). Runs after every deploy run, after the
# deferred migration pass. Never fails the run; `git pull` waits at most ~4 min
# here (60 s read, 120 s apply, 60 s re-check). Kill switch:
# ORION_POST_PULL_READONLY_VIEW=0.
sync_readonly_view() {
    [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ] || return 0
    [ -n "$ORION_DEPLOY_PINNED_HEAD" ] || return 0
    local line errf err helper="$REPO_ROOT/scripts/check_orion_readonly_view_live.py"
    if [ "${ORION_POST_PULL_READONLY_VIEW:-1}" = "0" ]; then
        line="skipped reason=disabled (ORION_POST_PULL_READONLY_VIEW=0)"
    elif [ ! -f "$helper" ]; then
        line="failed reason=helper_missing"
    else
        # stderr is kept: when python itself fails (import error, bad interpreter) its last line is the cause.
        errf=$(mktemp 2>/dev/null) || errf=""
        line=$(cd "$REPO_ROOT" && ORION_REBUILD_LOG="$REBUILD_LOG" python3 "$helper" --deploy </dev/null 2>"${errf:-/dev/null}") || true
        line=$(printf '%s\n' "$line" | awk 'NF' | tail -n 1)
        if [ -z "$line" ]; then
            err=""
            [ -n "$errf" ] && err=$(awk 'NF' "$errf" 2>/dev/null | tail -n 1 | cut -c1-200)
            line="failed reason=helper_printed_nothing${err:+ stderr=$err}"
        fi
        [ -n "$errf" ] && rm -f "$errf"
    fi
    echo "rebuild_services_from_git_diff.sh: READONLY_VIEW $line"
    rebuild_log "READONLY_VIEW $line"
}

# The cortex-routing census view (issue #4639). CREATE VIEW is a SELECT, so the
# migration auto-apply allowlist refuses the file, and the sky-trail READONLY_VIEW
# step above does not apply it (that step's blind-column contract is for
# substrate_action_outcomes). scripts/check_cortex_census_view_live.py --deploy
# re-applies scripts/sql/2026-12-07_cortex_routing_census_7d.sql when the view is
# missing or orion_readonly cannot SELECT it. Never fails the run. Kill switch:
# ORION_POST_PULL_CENSUS_VIEW=0.
sync_census_view() {
    [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ] || return 0
    [ -n "$ORION_DEPLOY_PINNED_HEAD" ] || return 0
    local line errf err helper="$REPO_ROOT/scripts/check_cortex_census_view_live.py"
    if [ "${ORION_POST_PULL_CENSUS_VIEW:-1}" = "0" ]; then
        line="skipped reason=disabled (ORION_POST_PULL_CENSUS_VIEW=0)"
    elif [ ! -f "$helper" ]; then
        line="failed reason=helper_missing"
    else
        errf=$(mktemp 2>/dev/null) || errf=""
        line=$(cd "$REPO_ROOT" && ORION_REBUILD_LOG="$REBUILD_LOG" python3 "$helper" --deploy </dev/null 2>"${errf:-/dev/null}") || true
        line=$(printf '%s\n' "$line" | awk 'NF' | tail -n 1)
        if [ -z "$line" ]; then
            err=""
            [ -n "$errf" ] && err=$(awk 'NF' "$errf" 2>/dev/null | tail -n 1 | cut -c1-200)
            line="failed reason=helper_printed_nothing${err:+ stderr=$err}"
        fi
        [ -n "$errf" ] && rm -f "$errf"
    fi
    echo "rebuild_services_from_git_diff.sh: CENSUS_VIEW $line"
    rebuild_log "CENSUS_VIEW $line"
}

# Orion's read-only role must not read an experiment arm, and every table it reads must be named by a grant file
# (#4190, #4085, #4279, #4280). scripts/check_orion_readonly_blind_live.py --line prints one ok|failed line; it goes
# to the run log as BLIND_GATE, where scripts/check_rebuild_log.py reports two same failures in a row at session
# start (#4303). Read-only; never fails the run. Kill switch: ORION_POST_PULL_BLIND_GATE=0.
check_blind_gate() {
    [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ] || return 0
    [ -n "$ORION_DEPLOY_PINNED_HEAD" ] || return 0
    local line helper="$REPO_ROOT/scripts/check_orion_readonly_blind_live.py"
    if [ "${ORION_POST_PULL_BLIND_GATE:-1}" = "0" ]; then
        line="skipped reason=disabled (ORION_POST_PULL_BLIND_GATE=0)"
    elif [ ! -f "$helper" ]; then
        line="failed reason=helper_missing"
    else
        line=$(cd "$REPO_ROOT" && timeout 1500 python3 "$helper" --line </dev/null 2>/dev/null | awk 'NF' | tail -n 1) || true
        [ -n "$line" ] || line="failed reason=helper_printed_nothing"
    fi
    echo "rebuild_services_from_git_diff.sh: BLIND_GATE $line"
    rebuild_log "BLIND_GATE $line"
    # Orion can read this folder, not the log above. The cron run already copies its line here (PR #6109).
    # Written from $line, not read back: another process may append to that log in between.
    if [ -d "$REPO_ROOT/logs" ]; then
        REBUILD_LOG="$REPO_ROOT/logs/orion-readonly-blind-gate.log" rebuild_log "BLIND_GATE $line"
    fi
}

# Every GRANT/REVOKE to orion_readonly and every orion_scope view that scripts/sql/*.sql promises,
# compared with the live database (#4040). The grant files are NOT on the post-pull auto-apply
# allowlist, so each one is applied by hand; a merged file nobody applied, or an applied grant a
# later drop-and-recreate lost, is silent. Nine PR reviews landed on that gap (#4036, #4228, #4316,
# #4753, #4784, #4838, #5257, #5291, #5778, #5977). scripts/check_orion_readonly_grants_live.py
# --line prints one ok|failed|skipped payload, run with $CHECK_PY (the venv python; athena's bare
# python3 has no psycopg2), which goes to the run log as GRANT_CHECK, where
# scripts/check_rebuild_log.py reports the same failure on two consecutive runs at session start
# (#4303's rule). It sits after apply_deferred_migrations so a table created by a migration deferred
# to this run is not read as a missing relation. Read-only, and it never fails the run: a lost read
# grant degrades Orion's digs, it breaks no service. Kill switch: ORION_POST_PULL_GRANT_CHECK=0.
check_grant_live() {
    [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ] || return 0
    [ -n "$ORION_DEPLOY_PINNED_HEAD" ] || return 0
    local line helper="$REPO_ROOT/scripts/check_orion_readonly_grants_live.py"
    if [ "${ORION_POST_PULL_GRANT_CHECK:-1}" = "0" ]; then
        line="skipped reason=disabled (ORION_POST_PULL_GRANT_CHECK=0)"
    elif [ ! -f "$helper" ]; then
        line="failed reason=helper_missing"
    else
        # 300, not 1500: this census is four round trips and the parse of 189 files, about 12 s live.
        line=$(cd "$REPO_ROOT" && timeout 300 "$CHECK_PY" "$helper" --line </dev/null 2>&1 \
               | awk 'NF' | grep -E '^(ok|failed|skipped) ' | tail -n 1) || true
        [ -n "$line" ] || line="failed reason=helper_printed_nothing"
    fi
    echo "rebuild_services_from_git_diff.sh: GRANT_CHECK $line"
    rebuild_log "GRANT_CHECK $line"
}

# The gh shim (Orion's review of PR #4366, round 2, Q4). Hub and harness-governor run the host's
# ~/.local/bin/gh through a read-only single-file bind mount. Before this step, a merge that changed
# scripts/gh_shim.sh or scripts/github_app_bot.py waited for a person to run scripts/install_gh_shim.sh; the
# next Claude Code session only printed one drift line. Now each deploy run runs install_gh_shim.sh --check,
# and on drift a plain install (refused unless this is the primary checkout on main; it writes in place, so
# the containers see the new bytes, and appends a line to ~/.orion/gh_shim_installs.log). It compares with
# the commit this run deployed, so main wins: an emergency --force-from-here copy is replaced at the next
# deploy run (logged as GH_SHIM installed). A host with no shim (no gh.real) is skipped, unless Hub or
# harness-governor runs on it: they need the shim, so that is a failure. Never fails the run. Kill switch:
# ORION_POST_PULL_GH_SHIM=0.
sync_gh_shim() {
    [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ] || return 0
    [ -n "$ORION_DEPLOY_PINNED_HEAD" ] || return 0
    local line out rc inst="$REPO_ROOT/scripts/install_gh_shim.sh" bin="${ORION_GH_SHIM_BIN:-$HOME/.local/bin}"
    if [ "${ORION_POST_PULL_GH_SHIM:-1}" = "0" ]; then
        line="skipped reason=disabled (ORION_POST_PULL_GH_SHIM=0)"
    elif [ ! -f "$inst" ]; then
        line="failed reason=helper_missing"
    elif [ ! -e "$bin/gh.real" ]; then
        if docker ps --format '{{.Names}}' 2>/dev/null | grep -qE -- '-(hub|harness-governor)$'; then
            line="failed reason=no_gh_real_but_hub_or_governor_runs_here"
        else
            line="skipped reason=no_shim_on_this_host"
        fi
    else
        rc=0
        ORION_GH_SHIM_EXPECT_REF="$ORION_DEPLOY_PINNED_HEAD" sh "$inst" --check </dev/null >/dev/null 2>&1 || rc=$?
        if [ "$rc" = "0" ]; then
            line="ok"
        elif [ "$rc" != "1" ]; then
            line="failed reason=check_exit_$rc"   # 2: could not read the deployed commit's shim
        elif out=$(sh "$inst" </dev/null 2>&1); then
            line="installed $(printf '%s\n' "$out" | grep -o 'orion-gh-shim: [0-9]*' | tail -n 1 | sed 's/.*: /marker=/')"
        else
            line="failed reason=install_failed err=$(printf '%s\n' "$out" | awk 'NF' | tail -n 1 | cut -c1-200)"
        fi
    fi
    echo "rebuild_services_from_git_diff.sh: GH_SHIM $line"
    rebuild_log "GH_SHIM $line"
}

# PERMISSION_HOOK: keep the hook that asks Juniper before a Claude deploy installed and current on this host
# (scripts/install_deploy_permission_gate.py), and the one that refuses `gh pr ready` while a pull request needs
# something this script cannot do (scripts/hooks/ready_to_pull.py). Runs on every deploy run, so Juniper's own pull installs it
# on a host that never had it. Never fails the run. Kill switch: ORION_POST_PULL_PERMISSION_HOOK=0.
sync_permission_hook() {
    [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ] || return 0
    [ -n "$ORION_DEPLOY_PINNED_HEAD" ] || return 0
    local line out inst="$REPO_ROOT/scripts/install_deploy_permission_gate.py"
    if [ "${ORION_POST_PULL_PERMISSION_HOOK:-1}" = "0" ]; then
        line="skipped reason=disabled (ORION_POST_PULL_PERMISSION_HOOK=0)"
    elif [ ! -f "$inst" ]; then
        line="failed reason=helper_missing"
    elif [ ! -d "${CLAUDE_CONFIG_DIR:-$HOME/.claude}" ]; then
        line="skipped reason=no_claude_on_this_host"
    elif python3 "$inst" --check-all </dev/null >/dev/null 2>&1; then
        line="ok"
    elif out=$(python3 "$inst" </dev/null 2>&1); then
        line="installed"
    else
        line="failed reason=install_failed err=$(printf '%s\n' "$out" | awk 'NF' | tail -n 1 | cut -c1-200)"
    fi
    echo "rebuild_services_from_git_diff.sh: PERMISSION_HOOK $line"
    rebuild_log "PERMISSION_HOOK $line"
    case "$line" in failed*) PERMISSION_HOOK_BAD="$line" ;; esac
    # The same in the folder Orion can read: are both hooks registered and current now? (their second review of PR #5969)
    out=$(python3 "$inst" --check-all </dev/null 2>&1 | tail -n 1 | tr -d '"')
    { mkdir -p "$REPO_ROOT/logs" && printf '%s READY_TO_PULL event=deploy_hooks head="%s" permission_hook="%s" check_all="%s"\n' \
        "$(date -u +%FT%TZ)" "$(printf '%s' "$ORION_DEPLOY_PINNED_HEAD" | cut -c1-12)" "$(printf '%s' "$line" | tr -d '"')" "$out" >>"$REPO_ROOT/logs/orion-ready-to-pull.log"; } 2>/dev/null ||
        echo "rebuild_services_from_git_diff.sh: WARNING: $REPO_ROOT/logs/orion-ready-to-pull.log could not be written, so Orion cannot see whether the hooks are in place" >&2
}

# Said last, where it is read. It does not fail the run: the services are deployed, and a missing ready-to-pull file
# refuses gh pr ready by itself (Orion's review of PR #5969, question 8).
PERMISSION_HOOK_BAD=""
warn_permission_hook() {
    [ -n "$PERMISSION_HOOK_BAD" ] || return 0
    echo "rebuild_services_from_git_diff.sh: WARNING: the deploy is done, but a Claude hook is not in place: $PERMISSION_HOOK_BAD" >&2
}

sync_fcc_sandbox() {
    [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ] || return 0
    local line helper="$REPO_ROOT/scripts/sync_fcc_sandbox_after_deploy.sh"
    if [ -z "$ORION_DEPLOY_PINNED_HEAD" ]; then
        # Not a deploy run: main was not origin/main when it started.
        return 0
    fi
    if [ "$1" != "ok" ]; then
        line="skipped reason=$1"
    elif [ "${ORION_POST_PULL_SANDBOX_SYNC:-1}" = "0" ]; then
        line="skipped reason=disabled (ORION_POST_PULL_SANDBOX_SYNC=0)"
    elif [ ! -x "$helper" ]; then
        line="skipped reason=helper_missing"
    else
        # stdout is the verdict; the sync's own diagnostics pass through on stderr.
        line=$("$helper" --wait-s "${ORION_SANDBOX_SYNC_WAIT_S:-0}" </dev/null) || true
        line=$(printf '%s\n' "$line" | awk 'NF' | tail -n 1)
        [ -n "$line" ] || line="failed reason=helper_printed_nothing"
        case "$line" in
            *result=skipped_turn_in_flight_external*)
                # Detached (own session, no terminal) so the pull returns now.
                if command -v setsid >/dev/null 2>&1; then
                    setsid "$helper" --wait-s "${ORION_SANDBOX_SYNC_RETRY_WAIT_S:-5400}" --log-to "$REBUILD_LOG" \
                        </dev/null >/dev/null 2>&1 9>&- &
                    line="$line retry=detached_pid_$!"
                else
                    line="$line retry=unavailable_no_setsid"
                fi
                ;;
        esac
    fi
    echo "rebuild_services_from_git_diff.sh: SANDBOX_SYNC $line"
    rebuild_log "SANDBOX_SYNC $line"
}

# Only their tests changed: not restarted, and their images keep the older tests until the next real change.
_left=""
for _svc in $TESTS_ONLY; do
    printf '%s\n' $SERVICES | grep -qx "$_svc" || _left="$_left $_svc"
done
if [ -n "$_left" ] && [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ]; then
    rebuild_log "TESTS_ONLY not_rebuilt=${_left# }"
    # Orion can read this folder, not the log above (PR #5909).
    if [ -d "$REPO_ROOT/logs" ]; then
        tail -n 1 "$REBUILD_LOG" >> "$REPO_ROOT/logs/orion-deploy-tests-only.log" 2>/dev/null || true
    fi
fi

if [ -z "${SERVICES//[$'\n\r\t ']}" ]; then
    # A failed second pass is reported on stderr but, like the first pass, never
    # fails the pull: there is nothing to rebuild, and the deploy gate holds.
    apply_deferred_migrations
    echo "rebuild_services_from_git_diff.sh: no affected services to rebuild on this host"
    echo "rebuild_services_from_git_diff.sh: (see rebuild_affected_services stderr above for host filter details)"
    if [ "$DRY_RUN" != "1" ] && [ "$LIST_ONLY" != "1" ]; then
        rebuild_log "NOTHING base=$LOG_BASE (no affected services on this host)"
    fi
    sync_readonly_view
    sync_census_view
    check_blind_gate
    check_grant_live
    sync_gh_shim
    sync_permission_hook
    record_deploy_state
    export_consult_source
    sync_fcc_sandbox ok
    report_readonly_grants
    warn_permission_hook
    exit 0
fi

echo "rebuild_services_from_git_diff.sh: affected services:"
printf '  - %s\n' $SERVICES

if [ "$LIST_ONLY" = "1" ]; then
    printf '%s\n' "$SERVICES"
    exit 0
fi

SAFE_BUILD="$REPO_ROOT/scripts/safe_docker_build.sh"
if [ ! -x "$SAFE_BUILD" ]; then
    echo "rebuild_services_from_git_diff.sh: missing executable $SAFE_BUILD" >&2
    exit 2
fi

# Post-merge on the primary checkout is an explicit operator opt-in — allow
# safe_docker_build's escape hatch in that case only.
ALLOW_SHARED=""
if [ "$ORION_POST_MERGE_REBUILD" = "1" ] || [ -f "$REPO_ROOT/.orion/post-merge-rebuild-enabled" ]; then
    ALLOW_SHARED="${ORION_ALLOW_SHARED_CHECKOUT_WRITE:-1}"
fi

CORTEX_EXEC="orion-cortex-exec"
CORTEX_LANES="cortex-exec cortex-exec-chat cortex-exec-spark cortex-exec-background"
ANALYTICS="orion-analytics"

FAILED=""
BLOCKED=""
SKIP_REASONS=""  # "<service> <why it was skipped>" per line
REBUILT=0

# Interrupted runs. Before this, a run killed mid-step just stopped: the log
# showed a START with no END, and nothing named what was left undone
# (2026-10-29: killed inside `orion-harness-governor up -d --build`; compose had
# stopped the old container and left the new one "Created", so no worker served
# orion:harness:run:request for ~9.5 h, and hub, thought and cortex-orch were
# never rebuilt). Now any exit before DONE -- a signal, or set -e -- writes an
# ABORT line naming the step in flight and the unfinished services, plus the
# command that finishes them, to the run log and to stderr. SIGKILL runs no
# trap: scripts/check_rebuild_log.py reports that case at the next run and at
# session start. Bash runs a trap only after the foreground compose step
# returns, so ABORT never cuts a step in half that was not already cut.
RUN_ACTIVE=0
CURRENT_SVC=""
IN_FLIGHT=""
QUEUED=""
on_abort() {
    [ "$RUN_ACTIVE" = "1" ] || return 0
    RUN_ACTIVE=0
    trap '' PIPE  # stdout may be the closed pipe that killed us; writes must fail, not re-signal
    local todo recreate cmd waiting="" migrate=""
    # Migrations deferred behind a backup and not yet applied: their consumers sit in FAILED,
    # refused by the deploy gate, waiting for the retry this run will no longer do.
    if [ "$APPLY_RC" = "3" ] && [ "$DEFERRED_RAN" != "1" ] && [ -n "$APPLIER" ]; then
        waiting="$FAILED"
        migrate="python3 scripts/apply_post_pull_migrations.py $(printf '%s ' $MIGRATIONS)"
        migrate="${migrate% }"
    fi
    todo=$(printf '%s\n' $CURRENT_SVC $QUEUED $waiting | awk 'NF && !seen[$0]++' | tr '\n' ' ')
    todo="${todo% }"
    recreate=""
    for _svc in $todo; do
        if printf '%s\n' $RECREATE | grep -qx "$_svc" 2>/dev/null; then
            recreate="$recreate $_svc"
        fi
    done
    recreate="${recreate# }"
    rebuild_log "ABORT reason=$1 in_flight=${IN_FLIGHT:-none} unfinished=${todo:-none} failed=${FAILED# }"
    if [ -n "$migrate" ]; then
        rebuild_log "ABORT-MIGRATIONS run first (deferred behind a backup, not applied): $migrate"
        {
            echo "rebuild_services_from_git_diff.sh: migrations were deferred behind a backup and are NOT applied; run first: $migrate"
        } >&2 2>/dev/null || true
    fi
    if [ -n "$todo" ]; then
        cmd="scripts/rebuild_services_from_git_diff.sh --services '$todo'${recreate:+ --recreate '$recreate'}"
        rebuild_log "ABORT-FINISH $cmd"
        {
            echo "rebuild_services_from_git_diff.sh: ABORTED ($1) during: ${IN_FLIGHT:-between steps}"
            echo "rebuild_services_from_git_diff.sh: not rebuilt: $todo"
            echo "rebuild_services_from_git_diff.sh: a container of the step in flight may be stopped or left 'Created' (docker ps -a)"
            echo "rebuild_services_from_git_diff.sh: finish from the primary main checkout: $cmd"
        } >&2 2>/dev/null || true
    fi
}
trap 'on_abort "exit rc=$?"' EXIT
trap 'on_abort SIGINT; exit 130' INT
trap 'on_abort SIGHUP; exit 129' HUP
trap 'on_abort SIGTERM; exit 143' TERM
trap 'on_abort SIGPIPE; exit 141' PIPE

# run_safe_build <service-dir> <compose args...>; sets rc.
run_safe_build() {
    local started
    started=$(date +%s) || started=0
    rebuild_log "START $*"
    IN_FLIGHT="$*"
    # safe_docker_build.sh writes why it refused here; the reason goes at the end of the END line (#5256).
    local refusal_file refusal=""
    refusal_file=$(mktemp 2>/dev/null) || refusal_file=""
    set +e
    if [ -n "$ALLOW_SHARED" ]; then
        ORION_REFUSAL_FILE="$refusal_file" ORION_ALLOW_SHARED_CHECKOUT_WRITE="$ALLOW_SHARED" "$SAFE_BUILD" "$@"
    else
        ORION_REFUSAL_FILE="$refusal_file" "$SAFE_BUILD" "$@"
    fi
    rc=$?
    set -e
    IN_FLIGHT=""
    if [ -n "$refusal_file" ]; then
        [ "$rc" -eq 0 ] || refusal=$(head -n 1 "$refusal_file" 2>/dev/null) || refusal=""
        rm -f "$refusal_file"
    fi
    rebuild_log "END rc=$rc seconds=$(($(date +%s) - started)) $*${refusal:+ reason=$refusal}"
}

if [ "$DRY_RUN" != "1" ]; then
    RUN_ACTIVE=1
    rebuild_log "RUN base=$LOG_BASE services=$(printf '%s ' $SERVICES)recreate=$(printf '%s ' $RECREATE)"
fi

# rebuild_one <service>: the full rebuild of one stack; adds it to FAILED,
# or counts it in REBUILT.
rebuild_one() {
    local svc="$1"
    RECREATE_FLAG=""
    if printf '%s\n' $RECREATE | grep -qx "$svc" 2>/dev/null; then
        RECREATE_FLAG="--force-recreate"
    fi

    # Profile-gated compose services of this stack that are RUNNING on this
    # host right now. A plain `up` never selects them, so before this they
    # kept their old image forever (orion-vision-retina-walkway). Never
    # starts a profile service that is not already running. The analytics
    # stack is brought up with its whole profile below, so skip it here.
    SKIP_PROFILE_ARGS=""
    if [ "$svc" = "$ANALYTICS" ]; then
        SKIP_PROFILE_ARGS="--skip-profile analytics"
    fi
    # shellcheck disable=SC2086
    PROFILE_SERVICES=$(python3 "$PY" --running-profile-services "$svc" $SKIP_PROFILE_ARGS || true)
    # Second compose files of this stack (docker-compose.<name>.yml) with a
    # container running from them now. A plain `up` only ever read
    # docker-compose.yml, so the Qwen caption lane (docker-compose.circe-qwen.yml)
    # kept its 2026-10-16 image and env through every pull (2026-10-20). Never
    # starts a lane that is not running; GPU-pool launch files are skipped.
    EXTRA_COMPOSE=$(python3 "$PY" --running-extra-compose "$svc" || true)

    # GPU-pool launch targets of this stack (config/gpu_pool.yaml `launch:`).
    # A STOPPED one was evicted by the pool on purpose: build its image, never
    # start it. Confirmed live 2026-10-16 04:02 UTC: a plain `up -d --build`
    # restarted diffusion-host under agent-gpu2 on gpu2, the lane controller
    # then refused every load/unload (seat_and_evicted_both_running) and no
    # picture rendered for 15 hours. The helper exits non-zero when it cannot
    # tell what the pool owns: that stack is skipped (FAILED), never plain-up'd.
    POOL_RC=0
    POOL_PLAN=$(python3 "$PY" --pool-held-services "$svc") || POOL_RC=$?
    if [ "$POOL_RC" -ne 0 ]; then
        echo "rebuild_services_from_git_diff.sh: FAILED $svc -- cannot read GPU pool ownership (exit $POOL_RC); not starting anything" >&2
        FAILED="$FAILED $svc"
        return 0
    fi
    POOL_HOLD=$(printf '%s\n' "$POOL_PLAN" | awk -F '\t' '$1 == "hold" { print $2 }')

    if [ "$DRY_RUN" = "1" ]; then
        if [ -n "$POOL_PLAN" ]; then
            echo "[dry-run] would build: $svc, then up -d --no-build --no-deps${RECREATE_FLAG:+ $RECREATE_FLAG} on its non-held services"
            if [ -n "$POOL_HOLD" ]; then
                # shellcheck disable=SC2086
                echo "[dry-run] would hold stopped (GPU pool evicted it): $svc" $POOL_HOLD
            fi
        else
            echo "[dry-run] would rebuild: $svc${RECREATE_FLAG:+ ($RECREATE_FLAG)}"
        fi
        if [ -x "$REPO_ROOT/services/$svc/scripts/pre_rebuild.sh" ]; then
            echo "[dry-run] would run first: services/$svc/scripts/pre_rebuild.sh"
        fi
        if [ -x "$REPO_ROOT/services/$svc/scripts/post_rebuild.sh" ]; then
            echo "[dry-run] would run after a good build: services/$svc/scripts/post_rebuild.sh"
        fi
        if [ -n "$PROFILE_SERVICES" ]; then
            printf '%s\n' "$PROFILE_SERVICES" | while IFS="$(printf '\t')" read -r profile name; do
                [ -n "$name" ] || continue
                echo "[dry-run] would rebuild running profile service: $svc --profile $profile $name"
            done
        fi
        if [ -n "$EXTRA_COMPOSE" ]; then
            printf '%s\n' "$EXTRA_COMPOSE" | while IFS="$(printf '\t')" read -r extra names; do
                [ -n "$extra" ] || continue
                echo "[dry-run] would rebuild running extra compose file: $svc --compose-file $extra $names"
            done
        fi
        REBUILT=$((REBUILT + 1))
        return 0
    fi

    echo ""
    echo "=== rebuild_services_from_git_diff: $svc ==="

    # A stack whose build reads generated source runs its own step first, and
    # can ship what compose does not after a good build (post_rebuild.sh, below):
    # orion-ai-town builds from its patched, gitignored upstream/ and keeps its
    # Convex functions outside compose, so a plain `up --build` shipped neither
    # (live town code sat at 2026-08-30 until 2026-10-23). Failure skips the stack.
    PRE_REBUILD="$REPO_ROOT/services/$svc/scripts/pre_rebuild.sh"
    if [ -x "$PRE_REBUILD" ]; then
        rebuild_log "PRE-START $svc"
        set +e
        "$PRE_REBUILD" </dev/null
        rc=$?
        set -e
        rebuild_log "PRE-END rc=$rc $svc"
        if [ "$rc" -ne 0 ]; then
            echo "rebuild_services_from_git_diff.sh: FAILED $svc -- services/$svc/scripts/pre_rebuild.sh exit $rc; not building" >&2
            FAILED="$FAILED $svc"
            return 0
        fi
    fi

    if [ -n "$POOL_PLAN" ]; then
        # Build first, then decide what to start from a FRESH look at docker:
        # the build takes minutes and the pool may evict a target meanwhile.
        run_safe_build "$svc" build
        if [ "$rc" -eq 0 ]; then
            POOL_RC=0
            POOL_PLAN=$(python3 "$PY" --pool-held-services "$svc") || POOL_RC=$?
            if [ "$POOL_RC" -ne 0 ]; then
                echo "rebuild_services_from_git_diff.sh: cannot re-read GPU pool ownership for $svc (exit $POOL_RC); built, not started" >&2
                rc=$POOL_RC
            else
                POOL_HOLD=$(printf '%s\n' "$POOL_PLAN" | awk -F '\t' '$1 == "hold" { print $2 }')
                POOL_UP=$(printf '%s\n' "$POOL_PLAN" | awk -F '\t' '$1 == "running" || $1 == "start" { print $2 }')
                if [ -n "$POOL_HOLD" ]; then
                    # The controller's next load starts the image built above.
                    # shellcheck disable=SC2086
                    echo "rebuild_services_from_git_diff.sh: GPU pool holds stopped:" $POOL_HOLD "-- built, not started"
                fi
                if [ -n "$POOL_UP" ]; then
                    # --no-deps: a depends_on edge must not start a held service.
                    # shellcheck disable=SC2086
                    run_safe_build "$svc" up -d --no-build --no-deps $RECREATE_FLAG $POOL_UP
                fi
            fi
        fi
    elif [ "$svc" = "$CORTEX_EXEC" ]; then
        # Match mesh-utilities/common/cortex_exec_fleet_helpers.sh lane bring-up.
        # shellcheck disable=SC2086
        run_safe_build "$svc" up -d --build $RECREATE_FLAG $CORTEX_LANES
    elif [ "$svc" = "$ANALYTICS" ]; then
        # Every long-running service in orion-analytics is intentionally behind
        # the `analytics` Compose profile (`analytics-dbt` is a separate tools
        # profile). Calling plain `up` selects nothing and exits with
        # "no service selected", which made the first post-merge rebuild of
        # the Curiosity dashboard fail despite a valid compose file.
        # shellcheck disable=SC2086
        run_safe_build "$svc" --profile analytics up -d --build $RECREATE_FLAG
    elif [ "$svc" = "orion-harness-governor" ]; then
        # --timeout beats the stop grace baked into the RUNNING container. Governors created
        # before 2026-12-17 carry 1000s and held a pull for 909s waiting on an agent turn.
        # shellcheck disable=SC2086
        run_safe_build "$svc" up -d --build --timeout 30 $RECREATE_FLAG
    else
        # shellcheck disable=SC2086
        run_safe_build "$svc" up -d --build $RECREATE_FLAG
    fi

    svc_failed=0
    if [ "$rc" -ne 0 ]; then
        echo "rebuild_services_from_git_diff.sh: FAILED $svc (exit $rc)" >&2
        svc_failed=1
    fi

    if [ -n "$PROFILE_SERVICES" ]; then
        TAB=$(printf '\t')
        while IFS="$TAB" read -r profile name; do
            [ -n "$name" ] || continue
            echo "=== rebuild_services_from_git_diff: $svc (running profile service $name, profile $profile) ==="
            # shellcheck disable=SC2086
            # </dev/null: the loop reads its list from stdin; nothing the build
            # runs may consume the remaining lines.
            run_safe_build "$svc" --profile "$profile" up -d --build $RECREATE_FLAG "$name" </dev/null
            if [ "$rc" -ne 0 ]; then
                echo "rebuild_services_from_git_diff.sh: FAILED $svc/$name (exit $rc)" >&2
                svc_failed=1
            fi
        done <<EOF_PROFILES
$PROFILE_SERVICES
EOF_PROFILES
    fi

    if [ -n "$EXTRA_COMPOSE" ]; then
        TAB=$(printf '\t')
        while IFS="$TAB" read -r extra names; do
            [ -n "$extra" ] && [ -n "$names" ] || continue
            echo "=== rebuild_services_from_git_diff: $svc (running extra compose file $extra: $names) ==="
            # Only the services running now, --no-deps: a stopped sibling in the
            # same file (or a depends_on edge) is never started.
            # shellcheck disable=SC2086
            run_safe_build "$svc" --compose-file "$extra" up -d --build --no-deps $RECREATE_FLAG $names </dev/null
            if [ "$rc" -ne 0 ]; then
                echo "rebuild_services_from_git_diff.sh: FAILED $svc/$extra (exit $rc)" >&2
                svc_failed=1
            fi
        done <<EOF_EXTRA
$EXTRA_COMPOSE
EOF_EXTRA
    fi

    # Only after every compose step passed: safe_docker_build.sh's main-checkout
    # and migration gates have let this tree deploy, and the stack is up.
    POST_REBUILD="$REPO_ROOT/services/$svc/scripts/post_rebuild.sh"
    if [ "$svc_failed" -eq 0 ] && [ -x "$POST_REBUILD" ]; then
        rebuild_log "POST-START $svc"
        set +e
        "$POST_REBUILD" </dev/null
        rc=$?
        set -e
        rebuild_log "POST-END rc=$rc $svc"
        if [ "$rc" -ne 0 ]; then
            echo "rebuild_services_from_git_diff.sh: FAILED $svc -- services/$svc/scripts/post_rebuild.sh exit $rc" >&2
            svc_failed=1
        fi
    fi

    if [ "$svc_failed" -ne 0 ]; then
        FAILED="$FAILED $svc"
    else
        REBUILT=$((REBUILT + 1))
    fi
}

# Ask whether $1 must wait for a start_before predecessor. Prints the reason
# (empty when it may start). A second argument of "failed-only" ignores BLOCKED:
# a skipped service is not a failure, and treating it as one lets the next
# dependent start while its predecessor is still only queued for retry.
# Returns non-zero when the checker itself failed. The caller must not start $1 then.
predecessor_block_reason() {
    local svc="$1" mode="${2:-}" rc reason
    set +e
    # --planned: a block passes on only through a service this run deploys.
    if [ "$mode" = "failed-only" ]; then
        # shellcheck disable=SC2086
        reason=$(python3 "$PY" --planned $SERVICES --predecessor-block "$svc" --failed $FAILED 2>/dev/null)
    else
        # shellcheck disable=SC2086
        reason=$(python3 "$PY" --planned $SERVICES --predecessor-block "$svc" --failed $FAILED $BLOCKED 2>/dev/null)
    fi
    rc=$?
    set -e
    if [ "$rc" -ne 0 ]; then
        return "$rc"
    fi
    printf '%s\n' "$reason"
}

# rebuild_queue <services...>: rebuild each in order; QUEUED always holds the
# ones not started yet, CURRENT_SVC the one in progress (for on_abort).
rebuild_queue() {
    QUEUED="$*"
    local block_reason block_rc
    for svc in "$@"; do
        QUEUED="${QUEUED#"$svc"}"
        QUEUED="${QUEUED# }"
        CURRENT_SVC="$svc"
        # A failed start_before predecessor must not be followed by the services
        # that read its new shape. Pageindex failing does not block anyone (#5451).
        # A crashed checker must not fail open and start the dependent anyway.
        set +e
        block_reason=$(predecessor_block_reason "$svc")
        block_rc=$?
        set -e
        if [ "$block_rc" -ne 0 ]; then
            echo "rebuild_services_from_git_diff.sh: FAILED $svc -- predecessor check exit $block_rc; not starting" >&2
            rebuild_log "FAIL $svc predecessor-check rc=$block_rc"
            FAILED="$FAILED $svc"
            CURRENT_SVC=""
            continue
        fi
        if [ -n "$block_reason" ]; then
            echo "rebuild_services_from_git_diff.sh: SKIP $svc -- $block_reason" >&2
            rebuild_log "SKIP $svc $block_reason"
            SKIP_REASONS="$SKIP_REASONS$svc $block_reason
"
            BLOCKED="$BLOCKED $svc"
            CURRENT_SVC=""
            continue
        fi
        rebuild_one "$svc"
        CURRENT_SVC=""
    done
}

# shellcheck disable=SC2086
rebuild_queue $SERVICES

# Files deferred behind a backup: wait, apply, then rebuild again the
# consumers the deploy gate refused above. Only services that FAILED and are
# named in a deferred file's REQUIRED-BY header, or got a missing right in the
# second grant pass, are retried, once.
apply_deferred_migrations
if [ "$DEFERRED_RAN" = "1" ] && [ -n "${FAILED//[$'\n\r\t ']}" ]; then
    set +e
    # shellcheck disable=SC2086
    NEEDS=$(cd "$REPO_ROOT" && "$CHECK_PY" "$APPLIER" --required-by $MIGRATIONS </dev/null 2>/dev/null)
    set -e
    RETRY=""
    STILL_FAILED=""
    for svc in $FAILED; do
        if printf '%s\n' $NEEDS $GRANTED_TO | grep -qx "$svc" 2>/dev/null; then
            RETRY="$RETRY $svc"
        else
            STILL_FAILED="$STILL_FAILED $svc"
        fi
    done
    if [ -n "${RETRY// }" ]; then
        echo ""
        echo "rebuild_services_from_git_diff.sh: deferred migration pass done; rebuilding the services the deploy gate refused:$RETRY"
        rebuild_log "RETRY-AFTER-MIGRATION services=${RETRY# }"
        FAILED="$STILL_FAILED"
        # shellcheck disable=SC2086
        rebuild_queue $RETRY
    fi
fi

# The retry above can bring a predecessor back. Services skipped only because
# it was down get one pass, in the order they were skipped (the queue order).
# Drop them from BLOCKED before that pass: the check would otherwise treat a
# skipped predecessor as already down and start its dependent beside it.
if [ "$DEFERRED_RAN" = "1" ] && [ -n "${BLOCKED//[$'\n\r\t ']}" ]; then
    RELEASED=""
    STILL_BLOCKED=""
    for svc in $BLOCKED; do
        set +e
        block_reason=$(predecessor_block_reason "$svc" failed-only)
        block_rc=$?
        set -e
        if [ "$block_rc" -ne 0 ]; then
            echo "rebuild_services_from_git_diff.sh: FAILED $svc -- predecessor check exit $block_rc; not starting" >&2
            rebuild_log "FAIL $svc predecessor-check rc=$block_rc"
            FAILED="$FAILED $svc"
            continue
        fi
        if [ -n "$block_reason" ]; then
            STILL_BLOCKED="$STILL_BLOCKED $svc"
        else
            RELEASED="$RELEASED $svc"
        fi
    done
    BLOCKED="$STILL_BLOCKED"
    if [ -n "${RELEASED//[$'\n\r\t ']}" ]; then
        echo ""
        echo "rebuild_services_from_git_diff.sh: rebuilding services skipped until a predecessor came back:$RELEASED"
        rebuild_log "RETRY-AFTER-PREDECESSOR services=${RELEASED# }"
        # shellcheck disable=SC2086
        rebuild_queue $RELEASED
    fi
fi

if [ -n "${BLOCKED//[$'\n\r\t ']}" ]; then
    echo "rebuild_services_from_git_diff.sh: still skipped:$BLOCKED" >&2
    FAILED="$FAILED $BLOCKED"
fi

# The last thing a failed run prints: each failed service, why, and the one
# command that finishes them. Asks the two database gates again, read-only.
explain_failures() {
    local svc why files todo order recreate=""
    todo=$(printf '%s\n' $FAILED | awk 'NF && !seen[$0]++')
    # Dependencies first. --services keeps the order it is given. An answer that is not the same set is not used.
    # shellcheck disable=SC2086
    order=$(python3 "$PY" --start-order $todo 2>/dev/null) || order=""
    if [ "$(printf '%s\n' $order | sort)" = "$(printf '%s\n' $todo | sort)" ]; then
        todo="$order"
    fi
    echo ""
    echo "NOT DEPLOYED. These still run their old version, or are down:"
    for svc in $todo; do
        # The newest skip reason, and only if it is still skipped.
        why=""
        if printf '%s\n' $BLOCKED | grep -qx "$svc"; then
            why=$(printf '%s' "$SKIP_REASONS" | awk -v s="$svc" '$1 == s { sub(/^[^ ]+ /, ""); r = $0 } END { print r }')
        fi
        if [ -z "$why" ]; then
            files=$(unapplied_for --with-reason "$svc" | awk 'NR > 1 { printf "; " } { printf "%s", $0 }')
            [ -z "$files" ] || why="its database migration is not applied: $files"
        fi
        if [ -z "$why" ] && [ -f "$REPO_ROOT/scripts/check_service_role_ready.py" ] &&
            ! (cd "$REPO_ROOT" && "$CHECK_PY" scripts/check_service_role_ready.py --service "$svc" </dev/null >/dev/null 2>&1); then
            why="its database login is not ready: python3 scripts/check_service_role_ready.py --service $svc"
        fi
        echo "  $svc: ${why:-its build or start failed; the error is above}"
        if printf '%s\n' $RECREATE | grep -qx "$svc"; then
            recreate="$recreate $svc"
        fi
    done
    echo "When the cause is fixed, finish with this one command:"
    echo "  scripts/rebuild_services_from_git_diff.sh --services '$(printf '%s\n' $todo | paste -sd' ' -)'${recreate:+ --recreate '${recreate# }'}"
}

echo ""
echo "rebuild_services_from_git_diff.sh: rebuilt $REBUILT service(s)"
if [ "$DRY_RUN" != "1" ]; then
    RUN_ACTIVE=0
    rebuild_log "DONE rebuilt=$REBUILT failed=${FAILED# }"
    echo "rebuild_services_from_git_diff.sh: run log: $REBUILD_LOG"
fi

if [ -n "${FAILED//[$'\n\r\t ']}" ]; then
    echo "rebuild_services_from_git_diff.sh: failures:$FAILED" >&2
    sync_readonly_view
    sync_census_view
    check_blind_gate
    check_grant_live
    sync_gh_shim
    sync_permission_hook
    record_deploy_state
    # Some stack did not deploy; the operator finishes it with --services, and
    # that run's success refreshes the sandbox.
    sync_fcc_sandbox rebuild_failures
    report_readonly_grants
    warn_permission_hook
    explain_failures >&2 || true
    exit 1
fi

sync_readonly_view
sync_census_view
check_blind_gate
check_grant_live
sync_gh_shim
sync_permission_hook
record_deploy_state
export_consult_source
sync_fcc_sandbox ok
report_readonly_grants
warn_permission_hook
exit 0
