#!/usr/bin/env bash
# Smoke AI Town LLM rail: gateway chat (llamacpp) + embeddings (vector-host).
set -euo pipefail

GATEWAY_URL="${AITOWN_LLM_GATEWAY_URL:-http://127.0.0.1:8210}"
MESH_IP="$(tailscale ip -4 2>/dev/null | head -1 || true)"
CONVEX_GATEWAY="${GATEWAY_URL}"
if [[ -n "${MESH_IP}" ]]; then
  CONVEX_GATEWAY="${GATEWAY_URL//127.0.0.1/${MESH_IP}}"
  CONVEX_GATEWAY="${CONVEX_GATEWAY//localhost/${MESH_IP}}"
fi

fail() { echo "smoke_llm_rail FAIL: $*" >&2; exit 1; }

echo "== gateway health =="
curl -fsS "${GATEWAY_URL}/health" >/dev/null || fail "gateway unreachable at ${GATEWAY_URL}"

echo "== gateway NPC opener (quick_background -> fast llama.cpp) =="
if ! CHAT="$(curl -fsS -X POST "${GATEWAY_URL}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -H 'X-Orion-Caller: ai-town-smoke' \
  -d '{"model":"quick_background","messages":[{"role":"system","content":"You are a friendly town resident. Give one short spoken greeting."},{"role":"user","content":"Greet your neighbor now."}],"max_tokens":120,"temperature":0}')"; then
  fail "NPC opener HTTP request"
fi
echo "${CHAT}" | python3 -c "import sys,json; d=json.load(sys.stdin); m=d['choices'][0]['message']; c=m.get('content') or ''; assert c.strip(), d; assert not m.get('reasoning_content'), d; print('NPC opener:', c.strip())" \
  || fail "NPC opener completion"

echo "== gateway embeddings (-> vector-host) =="
EMBED="$(curl -fsS -X POST "${GATEWAY_URL}/v1/embeddings" \
  -H 'Content-Type: application/json' \
  -d '{"model":"orion-vector-host","input":"smoke probe"}')"
echo "${EMBED}" | python3 -c "
import sys, json
d = json.load(sys.stdin)
vec = d['data'][0]['embedding']
model = d.get('model', '')
assert len(vec) == 1024, len(vec)
assert 'bge-large' in model, model
print('embed:', model, 'dim', len(vec))
" || fail "embeddings"

if docker ps --format '{{.Names}}' | rg -q '^orion-ai-town-backend-1$'; then
  echo "== convex backend container -> gateway =="
  docker exec orion-ai-town-backend-1 curl -fsS "${CONVEX_GATEWAY}/health" >/dev/null \
    || fail "convex backend cannot reach gateway at ${CONVEX_GATEWAY}"
  docker exec orion-ai-town-backend-1 curl -fsS -X POST "${CONVEX_GATEWAY}/v1/embeddings" \
    -H 'Content-Type: application/json' \
    -d '{"input":"from convex"}' | python3 -c "
import sys, json
d = json.load(sys.stdin)
assert len(d['data'][0]['embedding']) == 1024
print('convex-container embed ok')
" || fail "convex container embeddings"
fi

echo "smoke_llm_rail PASS"
