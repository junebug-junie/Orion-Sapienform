#!/usr/bin/env bash
# Post-deploy stamp census for PR #4516 (Orion r2 Q3): do NOT use a hardcoded #4456 rebuild time.
# Reads StartedAt from the stamp producer (durable-runs) and resolver (sql-writer), prints both,
# then runs a read-only census with deploy_at = durable-runs StartedAt (when new SourceQuery code
# can first write stamped events). Also prints min(occurred_at) per kind so a window that starts
# too early cannot be mistaken for "adapter broken".
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

started() {
  docker inspect -f '{{.State.StartedAt}}' "$1" 2>/dev/null || echo "MISSING"
}

DR="$(started orion-athena-durable-runs)"
SW="$(started orion-athena-sql-writer)"
HUB="$(started orion-athena-hub)"
DREAM="$(started orion-athena-dream 2>/dev/null || started orion-dream 2>/dev/null || echo MISSING)"

echo "image_started_at (UTC from docker inspect):"
echo "  durable-runs (stamp producer SourceQuery): $DR"
echo "  sql-writer   (output_used resolver):       $SW"
echo "  hub:                                       $HUB"
echo "  dream:                                     $DREAM"
echo
if [[ "$DR" == "MISSING" || "$DR" == "" ]]; then
  echo "refusing: durable-runs StartedAt missing — pass deploy time by hand to the SQL instead" >&2
  exit 2
fi

# Truncate fractional seconds for psql timestamptz literal if needed
DEPLOY_AT="${DR}"
echo "census window: occurred_at > durable-runs StartedAt ($DEPLOY_AT)"
echo

python3 scripts/orion_sql_read.py "
SELECT source_kind,
       count(*) AS n,
       count(correlation_id) AS with_corr,
       min(occurred_at) AS min_occurred_at,
       min(occurred_at) FILTER (WHERE correlation_id IS NOT NULL) AS min_stamped_at
  FROM temporal_self_event
 WHERE occurred_at > '${DEPLOY_AT}'::timestamptz
   AND source_kind IN ('visual_run','dream_cycle','dream_day','dream_hypothesis','retro_look')
 GROUP BY 1
 ORDER BY 1
"

echo
echo "path-(a) morning-after (same deploy_at) — 0 rows is not adapter-broken; see SQL file header:"
echo "  psql \"\$ORION_LIVE_DSN\" -v deploy_at=\"'${DEPLOY_AT}'\" -f scripts/sql/pr4456_output_used_arc_path_morning_after.sql"
