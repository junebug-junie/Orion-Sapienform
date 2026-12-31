#!/bin/sh
# Before editing or running: read .agents/wiki/deployments.md (deploy gates, migration gate, sandbox sync, kill switches).
# safe_docker_build.sh — wrapper around `docker compose` that requires live
# deployments to run from the clean, synchronized primary `main` checkout.
#
# Builds and read-only compose commands may run from development worktrees.
# `up`, however, changes the live runtime and therefore has one canonical
# source: the primary checkout on `main`, clean and equal to `origin/main`
# (or, when ORION_DEPLOY_PINNED_HEAD is set by a post-pull rebuild run, equal
# to that pinned commit and behind-or-equal to `origin/main`; see 2.1).
# This prevents a feature-named or stale worktree from becoming an accidental
# deployment source while preserving isolated worktrees for development.
#
# Usage:
#   scripts/safe_docker_build.sh <service-name> [--compose-file docker-compose.<name>.yml] [docker compose args...]
#
# --compose-file targets a second compose file of the same service INSTEAD of
# services/<service>/docker-compose.yml (never merged with it), e.g. the Qwen
# caption lane in services/orion-vision-host/docker-compose.circe-qwen.yml.
# Every check below still applies. Only docker-compose.<name>.yml basenames.
#
# Example:
#   scripts/safe_docker_build.sh orion-cortex-orch build
#   scripts/safe_docker_build.sh orion-cortex-orch up -d --build
#
set -e

# One line naming why this run refused, for a caller that keeps a log. rebuild_services_from_git_diff.sh sets
# ORION_REFUSAL_FILE and puts the line in the run log (#5256: 22 refusals were logged as "rc=1" and nothing else).
refused() {
    [ -n "${ORION_REFUSAL_FILE:-}" ] || return 0
    printf '%s\n' "$1" 2>/dev/null >"$ORION_REFUSAL_FILE" || true
}

# --- 1. Detect whether this is the shared/primary checkout -----------------
# A linked worktree has its own private git-dir (typically under
# <common-dir>/worktrees/<name>) that differs from the common git-dir shared
# by all worktrees. The primary/shared checkout's git-dir IS the common-dir.
#
# NOTE: this detection block is intentionally byte-for-byte duplicated in
# scripts/git_hooks/pre-commit rather than sourced from a shared file --
# that file gets copied verbatim by git into .git/hooks/ and must stay
# self-contained. If you fix a bug here, fix it there too. A THIRD, Python
# reimplementation of this same detection lives in
# scripts/hooks/destructive_git_guard.py's _is_shared_checkout(), and a
# FOURTH lives in scripts/git_hooks/orion-git-shim -- if you fix a bug in
# the detection logic itself, check whether it applies to all three of the
# others too.
_GITDIR=$(cd "$(git rev-parse --git-dir 2>/dev/null)" 2>/dev/null && pwd)
_COMMONDIR=$(cd "$(git rev-parse --git-common-dir 2>/dev/null)" 2>/dev/null && pwd)
IS_SHARED_CHECKOUT=0
if [ -n "$_COMMONDIR" ] && [ "$_GITDIR" = "$_COMMONDIR" ]; then
    IS_SHARED_CHECKOUT=1
fi

# --- 2. Validate service argument and its docker-compose.yml ---------------
SERVICE="$1"
if [ -z "$SERVICE" ]; then
    echo "safe_docker_build.sh: missing required <service-name> argument." >&2
    echo "Usage: scripts/safe_docker_build.sh <service-name> [--compose-file docker-compose.<name>.yml] [docker compose args...]" >&2
    exit 1
fi
shift

COMPOSE_FILE_NAME="docker-compose.yml"
if [ "$1" = "--compose-file" ]; then
    COMPOSE_FILE_NAME="$2"
    case "$COMPOSE_FILE_NAME" in
        docker-compose.yml) ;;
        docker-compose.*.yml)
            case "$COMPOSE_FILE_NAME" in
                */*|*..*)
                    echo "safe_docker_build.sh: --compose-file takes a basename, got '$COMPOSE_FILE_NAME'" >&2
                    exit 1 ;;
            esac ;;
        *)
            echo "safe_docker_build.sh: --compose-file must be docker-compose.<name>.yml, got '$COMPOSE_FILE_NAME'" >&2
            exit 1 ;;
    esac
    shift 2
fi

# --- 2.1. Require live deployments to originate from canonical main --------
IS_DEPLOY=0
for arg in "$@"; do
    if [ "$arg" = "up" ]; then
        IS_DEPLOY=1
        break
    fi
done

# --- 2.0. A Claude session needs Juniper's yes ------------------------------
# scripts/hooks/deploy_permission_gate.py shows Juniper the yes/no prompt; it
# requires ORION_DEPLOY_ASK in front of the command. If that is missing here,
# the deploy was started from somewhere the hook could not read, so nobody asked.
# Hub and cortex do not set CLAUDECODE. A terminal means a person typed it: a tmux
# started by a Claude session passes CLAUDECODE on to Juniper's own shell.
if [ -n "${CLAUDECODE:-}" ] && [ -z "${ORION_DEPLOY_ASK:-}" ] && [ ! -t 0 ] && [ ! -t 1 ] && [ ! -t 2 ] && [ "${ORION_SAFE_BUILD_PREFLIGHT_ONLY:-}" != "1" ]; then
    for arg in "$@"; do
        case "$arg" in
            up|restart|start|stop|down|kill|rm|create|pause|unpause|scale|watch)
                refused "claude_session_without_permission"
                echo "safe_docker_build.sh: REFUSING '$arg' for $SERVICE: this is a Claude session and Juniper was not asked." >&2
                echo "Claude: tell Juniper what this interrupts, then run it directly with ORION_DEPLOY_ASK=\"<that>\" in front. Juniper gets a yes/no prompt. If nobody is at the keyboard, leave it undone and say so on the pull request or on an issue labelled needs-juniper." >&2
                python3 "$(dirname "$0")/hooks/deploy_permission_gate.py" --record-refusal "safe_docker_build.sh $SERVICE $*" 2>/dev/null || true
                exit 1 ;;
        esac
    done
fi
# The variable is set, but only the hook turns it into a question. No hook = nobody asked.
if [ -n "${CLAUDECODE:-}" ] && [ -n "${ORION_DEPLOY_ASK:-}" ] && [ ! -t 0 ] && [ ! -t 1 ] && [ ! -t 2 ] && [ "${ORION_SAFE_BUILD_PREFLIGHT_ONLY:-}" != "1" ]; then
    for arg in "$@"; do
        case "$arg" in
            up|restart|start|stop|down|kill|rm|create|pause|unpause|scale|watch)
                python3 "$(dirname "$0")/install_deploy_permission_gate.py" --registered 2>/dev/null && break
                refused "permission_hook_not_installed"
                echo "safe_docker_build.sh: REFUSING '$arg' for $SERVICE: the hook that asks Juniper is not installed for this account, so nobody was asked." >&2
                echo "Claude: leave it undone and tell Juniper. The fix is python3 scripts/install_deploy_permission_gate.py; a deploy from Juniper's own terminal also installs it." >&2
                python3 "$(dirname "$0")/hooks/deploy_permission_gate.py" --record-refusal "safe_docker_build.sh $SERVICE $* (no hook installed)" 2>/dev/null || true
                exit 1 ;;
        esac
    done
fi

if [ "$IS_DEPLOY" = "1" ]; then
    if [ "$IS_SHARED_CHECKOUT" != "1" ]; then
        PRIMARY_ROOT=$(git worktree list --porcelain 2>/dev/null | awk '
            /^worktree / { sub(/^worktree /, ""); print; exit }
        ')
        refused "linked_worktree"
        echo "safe_docker_build.sh: REFUSING live deployment from a linked worktree." >&2
        echo "Deploy from the clean primary main checkout instead:" >&2
        echo "  cd \"${PRIMARY_ROOT:-<primary-checkout>}\"" >&2
        echo "  scripts/safe_docker_build.sh $SERVICE up -d --build" >&2
        exit 1
    fi

    CURRENT_BRANCH=$(git branch --show-current 2>/dev/null || true)
    if [ "$CURRENT_BRANCH" != "main" ]; then
        refused "branch_is_not_main"
        echo "safe_docker_build.sh: REFUSING live deployment from branch '$CURRENT_BRANCH'; main is required." >&2
        exit 1
    fi

    # A new, untracked file under docs/superpowers/ does not count: no image copies it, no service code reads it.
    # One such file refused 38 services on 2026-12-24. The rest of docs/ counts: Hub reads docs/charter/ live from the
    # mounted repo. git quotes odd names. A failed git status counts as dirty. Same rule in
    # rebuild_services_from_git_diff.sh, apply_post_pull_migrations.py and sync_fcc_sandbox_after_deploy.sh;
    # tests/test_deploy_migration_gate.py checks that the four agree.
    _STATUS=$(git status --porcelain 2>/dev/null) || _STATUS="!! git status failed"
    _DIRTY=$(printf '%s\n' "$_STATUS" | grep -vE '^\?\? "?docs/superpowers/' || true)
    if [ -n "$_DIRTY" ]; then
        refused "dirty_main files=$(printf '%s\n' "$_DIRTY" | head -n 10 | cut -c4- | paste -sd, -)"
        echo "safe_docker_build.sh: REFUSING live deployment from dirty main." >&2
        printf '%s\n' "$_DIRTY" | head -n 10 >&2
        echo "Commit, move, or remove local changes before deploying." >&2
        exit 1
    fi

    if ! git fetch --quiet origin main; then
        refused "origin_main_fetch_failed"
        echo "safe_docker_build.sh: REFUSING live deployment because origin/main could not be refreshed." >&2
        echo "Restore access to origin, then retry." >&2
        exit 1
    fi
    if ! ORIGIN_MAIN=$(git rev-parse --verify origin/main 2>/dev/null); then
        refused "origin_main_unavailable"
        echo "safe_docker_build.sh: REFUSING live deployment because origin/main is unavailable after fetch." >&2
        exit 1
    fi
    LOCAL_HEAD=$(git rev-parse HEAD 2>/dev/null)
    # ORION_DEPLOY_PINNED_HEAD: set by rebuild_services_from_git_diff.sh to the
    # full commit its run started on. A post-pull run brings services up one by
    # one over many minutes; a PR merging on GitHub mid-run used to refuse every
    # remaining service in ~1s (2026-10-20, three runs that day). With a pin,
    # main must still be exactly that commit, and that commit must be in
    # origin/main's history: main merely BEHIND is accepted, ahead or diverged
    # is still refused. Without the pin, main must equal origin/main.
    PINNED_HEAD="${ORION_DEPLOY_PINNED_HEAD:-}"
    if [ -n "$PINNED_HEAD" ]; then
        if [ "$LOCAL_HEAD" != "$PINNED_HEAD" ]; then
            refused "main_moved_during_run"
            echo "safe_docker_build.sh: REFUSING live deployment because main moved during this run." >&2
            echo "main=$LOCAL_HEAD pinned=$PINNED_HEAD (ORION_DEPLOY_PINNED_HEAD)" >&2
            exit 1
        fi
        if ! git merge-base --is-ancestor "$LOCAL_HEAD" "$ORIGIN_MAIN" 2>/dev/null; then
            refused "main_not_synchronized"
            echo "safe_docker_build.sh: REFUSING live deployment because main is not synchronized with origin/main." >&2
            echo "main=$LOCAL_HEAD origin/main=$ORIGIN_MAIN (pinned main is not in origin/main's history)" >&2
            exit 1
        fi
        if [ "$LOCAL_HEAD" != "$ORIGIN_MAIN" ]; then
            echo "safe_docker_build.sh: deploying pinned main=$LOCAL_HEAD; origin/main advanced to $ORIGIN_MAIN during this run." >&2
        fi
    elif [ "$LOCAL_HEAD" != "$ORIGIN_MAIN" ]; then
        refused "main_not_synchronized"
        echo "safe_docker_build.sh: REFUSING live deployment because main is not synchronized with origin/main." >&2
        echo "main=$LOCAL_HEAD origin/main=$ORIGIN_MAIN" >&2
        exit 1
    fi
fi

if [ ! -f "services/$SERVICE/$COMPOSE_FILE_NAME" ]; then
    echo "safe_docker_build.sh: no such service compose file: services/$SERVICE/$COMPOSE_FILE_NAME" >&2
    echo "Expected path does not exist. Check the service name and that you are" >&2
    echo "running this from the repo root." >&2
    exit 1
fi

# --- 2b. Refuse to ship a service whose live .env is behind its contract ---
# `.env` is gitignored and machine-local, so NO CI gate can ever see it drift
# behind the committed `.env_example`. This is the only chokepoint that can --
# every bring-up already routes through here. Blocks only on structured drift
# (a key present but short entries inside its JSON value), which no other tool
# in this repo can detect and which deploys cleanly and then does nothing:
# 2026-09-05, orion-sql-writer was four channels short and self_concept_history
# sat at 0 rows through two "successful" deploys. Missing whole keys only warn,
# since sync_local_env_from_example.py already fixes those.
# Never blocks on a read-only compose arg it cannot classify -- it runs for any
# invocation, and the cost of a skipped check is a silent outage.
if [ -f "scripts/check_env_template_parity.py" ]; then
    if ! python3 scripts/check_env_template_parity.py "$SERVICE"; then
        echo "" >&2
        refused "env_value_behind_contract"
        echo "REFUSING to deploy $SERVICE with a structured env value behind its contract." >&2
        echo "Deliberate exception: ORION_ALLOW_ENV_DRIFT=1 scripts/safe_docker_build.sh ..." >&2
        exit 1
    fi
fi

# Same blind spot, different symptom: check_service_hostname_refs.py has always
# read .env_example only, because it runs in CI and .env is gitignored. But .env
# is what the container reads, so a hand-edit to http://orion-notify:7140 passes
# CI green, deploys clean, and silently breaks notify -- ~20 PRs of recurring
# repair. Verified from inside a container 2026-09-05: `notify` and
# `orion-athena-notify` resolve, `orion-notify` resolves nowhere. Scoped to the
# service being deployed so an unrelated service's file cannot block this bring-up.
# The hatch is honoured HERE rather than inside the script: that script is also a
# CI gate, and teaching a CI gate to read an env var meant for deploys would give
# CI a bypass it must never have.
if [ -f "scripts/check_service_hostname_refs.py" ] && [ "${ORION_ALLOW_ENV_DRIFT:-}" != "1" ]; then
    if ! python3 scripts/check_service_hostname_refs.py \
            --include-live-env --service "$SERVICE"; then
        echo "" >&2
        refused "env_names_service_by_directory"
        echo "REFUSING to deploy $SERVICE: its live .env names a service by its" >&2
        echo "directory name, which resolves on no host. Use the compose service key." >&2
        echo "Deliberate exception: ORION_ALLOW_ENV_DRIFT=1 scripts/safe_docker_build.sh ..." >&2
        exit 1
    fi
fi

# --- 2c. Refuse to bring up a service whose required SQL migration is unapplied
# 2026-10-10 and 10-11: PRs #2594 and #2605 deployed orion-durable-runs before
# their services/orion-sql-db/manual_migration_*.sql had been applied; the
# service started, then failed every step with UndefinedTable until the
# migration was applied by hand. A migration declares who needs it with a
# header line `-- ORION-MIGRATION-REQUIRED-BY: <svc>, <svc>`; this asks the live
# database (read-only) whether each one the service needs is applied.
# Deploy-time, not a container boot guard: a service that refuses to start is
# worse than one that degrades. Only `up` is gated (build/config/logs/ps pass).
# Never auto-applies (a migration can be destructive); the post-pull flow
# applies the safe ones before its rebuilds (scripts/apply_post_pull_migrations.py).
# An unreachable database
# is UNKNOWN and refuses -- no answer is not "applied".
_GATE_UP=0
for _a in "$@"; do
    [ "$_a" = "up" ] && _GATE_UP=1
done
if [ "$_GATE_UP" = "1" ] && [ -f "scripts/check_sql_migrations_applied.py" ]; then
    if [ "${ORION_ALLOW_UNAPPLIED_MIGRATION:-}" = "1" ]; then
        echo "safe_docker_build.sh: ORION_ALLOW_UNAPPLIED_MIGRATION=1 -- SKIPPING the SQL migration gate for $SERVICE." >&2
    else
        # The repo venv has psycopg2; system python3 does not. Linked worktrees have
        # no .venv of their own, so reach the main checkout's via git's common dir
        # (same lookup as the Makefile's METRIC_PYTHON).
        _GATE_PY=python3
        _CD=$(git rev-parse --git-common-dir 2>/dev/null || true)
        if [ -x .venv/bin/python ]; then
            _GATE_PY=.venv/bin/python
        elif [ -n "$_CD" ] && [ -x "$_CD/../.venv/bin/python" ]; then
            _GATE_PY="$_CD/../.venv/bin/python"
        fi
        _GATE_RC=0
        "$_GATE_PY" scripts/check_sql_migrations_applied.py --service "$SERVICE" || _GATE_RC=$?
        if [ "$_GATE_RC" = "1" ]; then
            refused "migration_not_applied"
            echo "REFUSING to bring up $SERVICE: a SQL migration it needs is not applied (apply command above)." >&2
            echo "Deliberate exception: ORION_ALLOW_UNAPPLIED_MIGRATION=1 scripts/safe_docker_build.sh $SERVICE ..." >&2
            exit 1
        elif [ "$_GATE_RC" != "0" ]; then
            refused "migration_state_unknown"
            echo "REFUSING to bring up $SERVICE: whether its required SQL migrations are applied is UNKNOWN (see above)." >&2
            echo "Deliberate exception: ORION_ALLOW_UNAPPLIED_MIGRATION=1 scripts/safe_docker_build.sh $SERVICE ..." >&2
            exit 1
        fi
    fi
fi

# --- 2d. Refuse to bring up a service whose limited Postgres role is not ready.
# The migration gate only reads services/orion-sql-db/*.sql and only confirms
# tables, columns, indexes, and sequences. A REQUIRED-BY header on
# scripts/sql/*_create_role_*.sql would not hold this `up`: CREATE ROLE is
# none of those objects, and the file is a hand-applied production write. This
# check reads the service .env and the live role: that it can log in, and that it
# holds every privilege the registry lists. It runs before compose, so a refusal
# leaves the running container up.
if [ "$_GATE_UP" = "1" ] && [ -f "scripts/check_service_role_ready.py" ]; then
    if [ "${ORION_ALLOW_ROLE_NOT_READY:-}" = "1" ]; then
        echo "safe_docker_build.sh: ORION_ALLOW_ROLE_NOT_READY=1 -- SKIPPING the role gate for $SERVICE." >&2
    else
        _ROLE_PY=python3
        _ROLE_CD=$(git rev-parse --git-common-dir 2>/dev/null || true)
        if [ -x .venv/bin/python ]; then
            _ROLE_PY=.venv/bin/python
        elif [ -n "$_ROLE_CD" ] && [ -x "$_ROLE_CD/../.venv/bin/python" ]; then
            _ROLE_PY="$_ROLE_CD/../.venv/bin/python"
        fi
        _ROLE_RC=0
        "$_ROLE_PY" scripts/check_service_role_ready.py --service "$SERVICE" || _ROLE_RC=$?
        if [ "$_ROLE_RC" != "0" ]; then
            refused "postgres_role_not_ready"
            echo "REFUSING to bring up $SERVICE: its Postgres role is not ready (see above)." >&2
            echo "Deliberate exception: ORION_ALLOW_ROLE_NOT_READY=1 scripts/safe_docker_build.sh $SERVICE ..." >&2
            exit 1
        fi
    fi
fi

# Check-only: every refusal above ran (deploy pin, migration gate, role gate); stop before
# compose. For asking whether an `up` would be allowed without running it.
if [ "${ORION_SAFE_BUILD_PREFLIGHT_ONLY:-}" = "1" ]; then
    echo "safe_docker_build.sh: preflight only ($SERVICE $*): allowed" >&2
    exit 0
fi

# --- 3. Run docker compose with this repo's mandatory dual --env-file  -----
# AGENTS.md section 8 requires every docker compose invocation in this repo
# to load BOTH the root .env and the service's own .env, root first --
# docker compose only auto-loads a .env from its own working directory, and
# many services reference root-only vars (e.g. ${ORION_BUS_URL}) with no
# per-service duplicate, so cd'ing into the service dir and running plain
# `docker compose` (the original shape of this script) silently drops those
# vars. Stay at repo root and pass both --env-file flags plus -f explicitly,
# matching AGENTS.md's own documented pattern exactly. exec replaces this
# shell process so the wrapper's exit code is exactly docker compose's.
#
# Shell environment wins over --env-file for ${VAR} interpolation in the
# compose YAML. A Hub session that sourced services/orion-hub/.env (localhost
# POSTGRES_URI on 127.0.0.1:55432) into the deploy shell poisoned app-net
# rebuilds whose .env says orion-athena-sql-db:5432 (live 2026-12-06:
# durable-runs crash-looped). Drop keys named in root .env and the service
# .env from this process so --env-file supplies the values. Named-but-empty
# keys are unset too: the empty file value wins (same as a clean shell).
# Never drop PATH/HOME/compose/docker process keys, or this wrapper's own
# names (SERVICE, COMPOSE_FILE_NAME, …): an env file that assigned those
# used to unset the wrapper mid-flight and expand empty compose paths
# (Orion probe on PR #4482 head 6da933c9d715). Migration gate uses
# ORION_PG_* defaults (localhost:55432), not POSTGRES_URI, so host DB
# checks stay reachable. Override: ORION_ALLOW_SHELL_COMPOSE_ENV=1.
_orion_shell_compose_denylist() {
    case "$1" in
        PATH|HOME|USER|LOGNAME|SHELL|PWD|OLDPWD|TMPDIR|TERM|LANG|LC_ALL| \
        COMPOSE_PROJECT_NAME|COMPOSE_FILE|COMPOSE_PROFILES|DOCKER_HOST| \
        DOCKER_CONTEXT|DOCKER_CERT_PATH|DOCKER_TLS_VERIFY| \
        SERVICE|COMPOSE_FILE_NAME|IS_SHARED_CHECKOUT|IS_DEPLOY| \
        CURRENT_BRANCH|PRIMARY_ROOT) return 0 ;;
        *) return 1 ;;
    esac
}

_orion_parse_env_assignment_key() {
    # stdin line already stripped of leading whitespace/export by caller.
    # stdout: KEY when line is KEY=... (incl. empty value); else nothing.
    _orion_env_line=$1
    case "$_orion_env_line" in
        ''|\#*) return 0 ;;
        *=*) ;;
        *) return 0 ;;
    esac
    _orion_env_key="${_orion_env_line%%=*}"
    case "$_orion_env_key" in
        ''|*[!A-Za-z0-9_]*) return 0 ;;
    esac
    case "$_orion_env_line" in
        "$_orion_env_key"=*) printf '%s\n' "$_orion_env_key" ;;
    esac
}

_orion_collect_env_keys() {
    # stdin: env file. stdout: KEY per line (including KEY= empty values).
    # Only real assignments (must contain '='). Bare words are ignored.
    while IFS= read -r _orion_env_line || [ -n "$_orion_env_line" ]; do
        case "$_orion_env_line" in
            ''|\#*) continue ;;
        esac
        _orion_env_line=$(printf '%s' "$_orion_env_line" | sed 's/^[[:space:]]*//;s/^export[[:space:]]\{1,\}//')
        _orion_env_key=$(_orion_parse_env_assignment_key "$_orion_env_line")
        [ -n "$_orion_env_key" ] || continue
        if _orion_shell_compose_denylist "$_orion_env_key"; then
            continue
        fi
        printf '%s\n' "$_orion_env_key"
    done
}

# Refuse env files that assign wrapper-owned names: denylist alone would
# keep the wrapper alive, but the line is still a footgun for operators.
for _orion_env_file in .env "services/$SERVICE/.env"; do
    [ -f "$_orion_env_file" ] || continue
    while IFS= read -r _orion_env_line || [ -n "$_orion_env_line" ]; do
        case "$_orion_env_line" in ''|\#*) continue ;; esac
        _orion_env_line=$(printf '%s' "$_orion_env_line" | sed 's/^[[:space:]]*//;s/^export[[:space:]]\{1,\}//')
        _orion_env_key=$(_orion_parse_env_assignment_key "$_orion_env_line")
        case "$_orion_env_key" in
            SERVICE|COMPOSE_FILE_NAME)
                refused "env_assigns_wrapper_name"
                echo "safe_docker_build.sh: REFUSING $SERVICE: $_orion_env_file assigns wrapper-owned ${_orion_env_key}= (would self-clobber compose paths)." >&2
                exit 1 ;;
        esac
    done < "$_orion_env_file"
done
unset _orion_env_file _orion_env_key _orion_env_line

if [ "${ORION_ALLOW_SHELL_COMPOSE_ENV:-}" = "1" ]; then
    echo "safe_docker_build.sh: ORION_ALLOW_SHELL_COMPOSE_ENV=1 -- keeping shell env for compose interpolation ($SERVICE)." >&2
else
    _orion_dropped=""
    for _orion_env_file in .env "services/$SERVICE/.env"; do
        [ -f "$_orion_env_file" ] || continue
        while IFS= read -r _orion_env_key || [ -n "$_orion_env_key" ]; do
            [ -n "$_orion_env_key" ] || continue
            # Set (even empty) in this shell? ${VAR+x} is x when set.
            eval "[ \"\${$_orion_env_key+x}\" = x ]" || continue
            case " $_orion_dropped " in
                *" $_orion_env_key "*) continue ;;
            esac
            unset "$_orion_env_key" 2>/dev/null || true
            _orion_dropped="${_orion_dropped} ${_orion_env_key}"
        done <<EOF
$(_orion_collect_env_keys < "$_orion_env_file")
EOF
    done
    if [ -n "$_orion_dropped" ]; then
        _orion_dropped_n=$(printf '%s' "$_orion_dropped" | wc -w | tr -d ' ')
        echo "safe_docker_build.sh: dropped ${_orion_dropped_n} shell key(s) so --env-file wins for $SERVICE:${_orion_dropped}" >&2
    fi
    unset _orion_dropped _orion_dropped_n _orion_env_file _orion_env_key _orion_env_line
fi

# --- 2.5. Best-effort collision-visibility heartbeat ------------------------
# Advisory only, never blocks the build: this repo has had a real incident
# of concurrent agents stepping on each other's docker deploys (see header),
# and separately, live sessions have reported real collisions from multiple
# concurrent agents working similar topics. Announce the action on the
# shared host-local agent board (scripts/agent_board.py) before running it,
# so a concurrent session's `agent_board.py checkin` sees it. Every call
# through this wrapper heartbeats, not just build/up -- config/logs/ps calls
# are cheap to announce too and the wrapper has no reliable way to tell
# which subcommands are read-only vs mutating across arbitrary compose args.
#
# Resolve agent_board.py relative to THIS script's own location, not the
# caller's cwd/git-toplevel -- this wrapper can be invoked via a relative
# path or from a subdirectory, and cwd is not guaranteed to be the repo root
# even in normal use. `$0`'s directory is always this repo's scripts/, where
# agent_board.py lives as a sibling file.
# Written last, after every refusal check and the preflight exit, so a board "up" line means compose was run
# (scripts/check_rebuild_log.py compares those lines with Juniper's recorded yes).
_SCRIPT_DIR_FOR_BOARD=$(cd "$(dirname "$0")" && pwd)
if [ -f "$_SCRIPT_DIR_FOR_BOARD/agent_board.py" ] && command -v python3 >/dev/null 2>&1; then
    if [ -n "${CLAUDE_CODE_SESSION_ID:-}" ]; then
        python3 "$_SCRIPT_DIR_FOR_BOARD/agent_board.py" heartbeat \
            --summary "docker compose $* for services/$SERVICE/$COMPOSE_FILE_NAME" \
            --task "deploy:$SERVICE" --session-id "$CLAUDE_CODE_SESSION_ID" >/dev/null 2>&1 || true
    else
        python3 "$_SCRIPT_DIR_FOR_BOARD/agent_board.py" heartbeat \
            --summary "docker compose $* for services/$SERVICE/$COMPOSE_FILE_NAME" \
            --task "deploy:$SERVICE" >/dev/null 2>&1 || true
    fi
fi

# Cover checkout .env files before these containers are created. Turns run as
# root, so a mode bit does not hide those files. Fail closed: a checkout we
# cannot list must not start with the secrets still readable. These four are
# the containers whose checkout bind a turn can read. mesh-guardian and the
# gpu lane read services/*/.env to run compose, so they stay uncovered. The
# generated file is gitignored.
_secret_mounts=""
# Only the main compose file. A variant file that does not define the service
# would gain that service from the override, so the cover stays on the file
# that has it.
_cover_service=0
case "$SERVICE" in
    orion-harness-governor|orion-mind|orion-durable-runs|orion-cocreation-signals)
        _cover_service=1
        ;;
esac
if [ "$_cover_service" = 1 ] && [ "$COMPOSE_FILE_NAME" = "docker-compose.yml" ]; then
    if [ -z "${HOME:-}" ]; then
        refused "home_unset"
        echo "safe_docker_build.sh: REFUSING $SERVICE: HOME is unset, so the secret-file cover has nowhere to live." >&2
        exit 1
    fi
    if ! command -v python3 >/dev/null 2>&1; then
        refused "python3_missing"
        echo "safe_docker_build.sh: REFUSING $SERVICE: python3 is missing, so secret files would stay readable." >&2
        exit 1
    fi
    _secret_mounts="services/$SERVICE/docker-compose.secret-mounts.yml"
    python3 "$_SCRIPT_DIR_FOR_BOARD/harness_secret_mounts.py" \
        --service "$SERVICE" \
        --env-file .env \
        --env-file "services/$SERVICE/.env" \
        --out "$_secret_mounts" \
        --blank "${HOME}/.orion/harness-secret-blank"
fi

if [ -n "$_secret_mounts" ]; then
    _cover_check=0
    for _arg in "$@"; do
        if [ "$_arg" = "up" ]; then
            _cover_check=1
        fi
    done
    if [ "$_cover_check" = "1" ]; then
        docker compose \
            --env-file .env \
            --env-file "services/$SERVICE/.env" \
            -f "services/$SERVICE/$COMPOSE_FILE_NAME" \
            -f "$_secret_mounts" \
            "$@"
        _rc=$?
        if [ "$_rc" -ne 0 ]; then
            exit "$_rc"
        fi
        _compose_key=$(python3 "$_SCRIPT_DIR_FOR_BOARD/harness_secret_mounts.py" \
            --service "$SERVICE" --print-compose-key) || exit 1
        _cid=$(docker compose \
            --env-file .env \
            --env-file "services/$SERVICE/.env" \
            -f "services/$SERVICE/$COMPOSE_FILE_NAME" \
            -f "$_secret_mounts" \
            ps -q "$_compose_key")
        if [ -z "$_cid" ]; then
            refused "secret_cover_unchecked"
            echo "safe_docker_build.sh: REFUSING: $SERVICE is up but its container id is missing, so the secret-file cover was not checked." >&2
            exit 1
        fi
        docker inspect -f '{{range .Mounts}}{{.Destination}}{{"\n"}}{{end}}' "$_cid" \
            | python3 "$_SCRIPT_DIR_FOR_BOARD/harness_secret_mounts.py" \
                --check-covered --out "$_secret_mounts"
        exit $?
    fi
exec docker compose \
    --env-file .env \
    --env-file "services/$SERVICE/.env" \
    -f "services/$SERVICE/$COMPOSE_FILE_NAME" \
    -f "$_secret_mounts" \
    "$@"
fi
exec docker compose \
    --env-file .env \
    --env-file "services/$SERVICE/.env" \
    -f "services/$SERVICE/$COMPOSE_FILE_NAME" \
    "$@"
