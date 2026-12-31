#!/usr/bin/env bash
# Rebuilds upstream/ from the pin before every post-pull rebuild of
# orion-ai-town (scripts/rebuild_services_from_git_diff.sh runs this first;
# exit != 0 skips the stack). The frontend image builds from the gitignored
# upstream/, so without this a pull rebuilt it from whatever upstream/ held:
# the live town ran 2026-08-30 code until 2026-10-23. post_rebuild.sh pushes
# the Convex functions once the stack is up.
#
# 1. Save upstream/'s changes (tracked vs HEAD, plus untracked file contents).
# 2. Reset tracked files to the pin and delete files the patches create and
#    the overlay copies, so the chain applies from scratch every time
#    (re-applying on a patched tree stops at orion-conversation-proximity.patch).
# 3. Apply the chain.
# 4. Regenerate convex/_generated/ so the image build sees new modules.
#
# Before any of that it refuses unless athena's nightly job saved and checked a copy
# of the town's world in the last 24 hours: reverting code does not undo what a rule
# did to the world. The job is scripts/backup/orion_backup_ai_town.py.
#
# Override: AITOWN_ALLOW_EXAMPLE_CARDS=1 (deploy with the redacted example
# cards), AITOWN_BACKUP_ROOT (default ~/.orion).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UPSTREAM="${ROOT}/upstream"

# There is no override: a fresh copy takes about 9 minutes, and going without one is Juniper's call.
MARKER="${AITOWN_TEST_BACKUP_MARKER:-/mnt/telemetry/orion-circe/ai-town/backup-checked.txt}"
if [[ -n "${AITOWN_TEST_BACKUP_MARKER:-}" ]]; then
  echo "pre_rebuild: AITOWN_TEST_BACKUP_MARKER is set -- NOT reading the town's real backup time" >&2
fi
FRESH_COPY="take one first, on athena, from the primary checkout: PYTHONPATH=. venv/bin/python scripts/backup/orion_backup_ai_town.py (it needs the town's backend up; if it is stopped, on circe: scripts/safe_docker_build.sh orion-ai-town up -d --wait backend)"
TAKEN="" COPY=""
if [[ -f "${MARKER}" ]]; then
  read -r TAKEN COPY < "${MARKER}" || true
fi
if [[ ! "${TAKEN}" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$ ]] || ! TAKEN_S="$(date -u -d "${TAKEN}" +%s)"; then
  echo "pre_rebuild: no checked backup of the town on record (${MARKER}) -- ${FRESH_COPY}" >&2
  exit 1
fi
AGE_S=$(( $(date -u +%s) - TAKEN_S ))
if (( AGE_S > 86400 || AGE_S < -300 )); then
  echo "pre_rebuild: the newest checked backup of the town is from ${TAKEN}, not the last 24 hours -- ${FRESH_COPY}" >&2
  exit 1
fi
echo "pre_rebuild: town backup from ${TAKEN} (${COPY})"

if [[ ! -d "${UPSTREAM}/.git" ]]; then
  echo "pre_rebuild: missing ${UPSTREAM} -- clone upstream first (README.md)" >&2
  exit 1
fi
# Without the local cards the Juniper join text renders from the redacted
# example and replaces the real one in the live world (circe, 2026-10-23).
if [[ ! -f "${ROOT}/cards/town_cards.local.yaml" && "${AITOWN_ALLOW_EXAMPLE_CARDS:-0}" != "1" ]]; then
  echo "pre_rebuild: cards/town_cards.local.yaml missing -- copy it from the operator host" \
    "(owner-only, gitignored) or set AITOWN_ALLOW_EXAMPLE_CARDS=1" >&2
  exit 1
fi
REF="$(sed -n 's/^AITOWN_UPSTREAM_REF=\([0-9a-f]\{40\}\)$/\1/p' "${ROOT}/.env_example")"
if [[ -z "${REF}" ]]; then
  echo "pre_rebuild: no 40-hex AITOWN_UPSTREAM_REF in .env_example" >&2
  exit 1
fi
# A pin bump also changes package.json and node_modules: do it by hand.
HEAD_REF="$(git -C "${UPSTREAM}" rev-parse HEAD)"
if [[ "${HEAD_REF}" != "${REF}" ]]; then
  echo "pre_rebuild: upstream HEAD ${HEAD_REF} is not the pin ${REF} -- after" \
    "'git -C upstream checkout --detach ${REF}' and 'npm ci', rerun" >&2
  exit 1
fi

BACKUP_ROOT="${AITOWN_BACKUP_ROOT:-${HOME}/.orion}"
BACKUP="${BACKUP_ROOT}/aitown-upstream-backup-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "${BACKUP}/untracked"
git -C "${UPSTREAM}" diff HEAD > "${BACKUP}/tracked.diff"
git -C "${UPSTREAM}" status --short > "${BACKUP}/status.txt"
(cd "${UPSTREAM}" && git ls-files --others --exclude-standard -z | xargs -0 -r cp --parents -t "${BACKUP}/untracked")
# Keep the newest 10.
ls -1d "${BACKUP_ROOT}"/aitown-upstream-backup-* | sort -r | tail -n +11 | while read -r old; do
  rm -r -- "${old}"
done
echo "pre_rebuild: saved upstream changes to ${BACKUP}"

git -C "${UPSTREAM}" checkout -q "${REF}" -- .
for patch in "${ROOT}"/patches/*.patch; do
  awk '/^diff --git /{f=substr($4,3)} /^new file mode/{print f}' "${patch}"
done | while read -r created; do
  rm -f -- "${UPSTREAM:?}/${created}"
done
# Overlay files, plus any overlay directory the pin does not have (convex/sim/)
# as a whole, so a file later dropped from overlay/ does not linger and deploy.
if [[ -d "${ROOT}/overlay" ]]; then
  (cd "${ROOT}/overlay" && find . -mindepth 1 -type d | sort) | while read -r dir; do
    dir="${dir#./}"
    if ! git -C "${UPSTREAM}" cat-file -e "${REF}:${dir}" 2>/dev/null; then
      rm -rf -- "${UPSTREAM:?}/${dir:?}"
    fi
  done
  (cd "${ROOT}/overlay" && find . -type f) | while read -r file; do
    rm -f -- "${UPSTREAM:?}/${file#./}"
  done
fi
bash "${ROOT}/scripts/apply_upstream_patches.sh"
# The image build type-checks convex/ against convex/_generated/, which only
# `convex dev` (post_rebuild.sh, after the build) used to regenerate. A new
# module failed the build on circe 2026-10-29: crons.ts called internal.sim.*
# and the pin's api.d.ts has no sim. codegen writes only _generated/ and does
# not change the deployment, but it reads the running backend, so start the
# backend first (a no-op when it runs): otherwise a stopped stack fails here
# and the skipped `up` never starts it again.
if [[ -n "${AITOWN_TEST_BACKEND_UP:-}" ]]; then
  bash -c "${AITOWN_TEST_BACKEND_UP}"
else
  bash "${ROOT}/../../scripts/safe_docker_build.sh" orion-ai-town up -d --wait backend
fi
bash "${ROOT}/scripts/run_convex.sh" codegen --typecheck disable
echo "pre_rebuild: upstream/ is the pin plus the patch chain, codegen done"
