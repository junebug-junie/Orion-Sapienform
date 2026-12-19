#!/usr/bin/env bash
# Orion Signals mesh smoke checks — bus Redis + the trace stack.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIGNALS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${SIGNALS_DIR}/.env"

if [[ -f "${ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  set -a
  source "${ENV_FILE}"
  set +a
fi

PROJECT="${PROJECT:-orion-athena}"
TEMPO_PORT="${TEMPO_HTTP_PORT:-3200}"
GRAFANA_PORT="${GRAFANA_HTTP_PORT:-3001}"
BUS_CONTAINER="orion-${PROJECT}-bus-core"
FAILURES=0

pass() { echo "PASS: $*"; }
fail() { echo "FAIL: $*" >&2; FAILURES=$((FAILURES + 1)); }

echo "=== Orion Signals smoke (project=${PROJECT}) ==="

if docker ps --format '{{.Names}}' | grep -qx "${BUS_CONTAINER}"; then
  if docker exec "${BUS_CONTAINER}" redis-cli ping 2>/dev/null | grep -q PONG; then
    pass "bus-core redis ping (${BUS_CONTAINER})"
  else
    fail "bus-core redis ping (${BUS_CONTAINER})"
  fi
else
  echo "SKIP: bus-core container '${BUS_CONTAINER}' not running"
fi

if curl -fsS "http://127.0.0.1:${TEMPO_PORT}/ready" >/dev/null 2>&1; then
  pass "tempo /ready (port ${TEMPO_PORT})"
else
  fail "tempo /ready (port ${TEMPO_PORT})"
fi

if curl -fsS "http://127.0.0.1:${GRAFANA_PORT}/api/health" >/dev/null 2>&1; then
  pass "grafana /api/health (port ${GRAFANA_PORT})"
else
  fail "grafana /api/health (port ${GRAFANA_PORT})"
fi

if curl -fsS "http://127.0.0.1:8889/metrics" >/dev/null 2>&1; then
  pass "collector /metrics (port 8889)"
else
  fail "collector /metrics (port 8889)"
fi

echo ""
if [[ "${FAILURES}" -gt 0 ]]; then
  echo "Smoke failed (${FAILURES} check(s))." >&2
  exit 1
fi
echo "Smoke passed."
