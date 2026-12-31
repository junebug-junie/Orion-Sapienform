#!/bin/sh
set -e

# Nothing here writes ~/.fcc: it is mounted read-only (spec 2026-12-03, A1), because the model
# proxy orion-fcc reads that folder at start. Orion's GitHub token reaches the sandbox push auth
# and gh from the container env (ORION_GITHUB_TOKEN / GH_TOKEN), not from ~/.fcc/.env.
# (Before 2026-12-03 this script appended GITHUB_PAT and FIRECRAWL_API_KEY to ~/.fcc/.env.)

exec "$@"
