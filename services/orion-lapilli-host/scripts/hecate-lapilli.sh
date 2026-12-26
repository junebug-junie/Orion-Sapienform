#!/usr/bin/env bash
# Tinfield-1 on Lapilli in the agent-deep lane: hecate-lapilli.sh <docker compose args>.
# LAPILLI_CONFIG=hecate-2x-peer-exclusive.json picks another file from config/ (run A of the test plan).
# The lane door rides along as it does with hecate-deep.sh: `up` starts it first (it waits for the engine on
# 127.0.0.1:18021), `stop`/`down`/`kill` stop it first, unless vLLM is up and using it.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[[ "$(hostname -s)" == hecate ]] || { echo 'Hecate only' >&2; exit 1; }
running() { [[ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null || true)" == true ]]; }
# safe_docker_build.sh refuses a service without a .env. Ours is its template (it holds no secret).
[[ -f services/orion-lapilli-host/.env ]] || cp services/orion-lapilli-host/.env_example services/orion-lapilli-host/.env
if [[ " $* " == *' up '* ]]; then
  for engine in orion-hecate-vllm-host orion-hecate-strata-deep-eval; do
    if running "$engine"; then
      echo "Reserve agent-deep and stop $engine before starting Lapilli." >&2; exit 1
    fi
  done
  # safe_docker_build.sh lets a key in .env win over the command line, so a leftover one would pick the model unseen.
  leftover=$(grep -EnsH '^[[:space:]]*(export[[:space:]]+)?LAPILLI_(PROFILE|CONFIG)=' .env services/orion-lapilli-host/.env || true)
  if [[ -n "$leftover" ]]; then
    echo "$leftover" >&2
    echo 'Remove that line: LAPILLI_PROFILE and LAPILLI_CONFIG are given on the command line only.' >&2; exit 1
  fi
  echo "Announcing: ${LAPILLI_PROFILE:-the test profile, which gets none of the work Orion does}"
  config="services/orion-lapilli-host/config/${LAPILLI_CONFIG:-hecate-2x.json}"
  [[ -f "$config" ]] || { echo "No such config: $config" >&2; exit 1; }
  pack=/mnt/models/lapilli/Tinfield-1-Q4_K_XL.basalt
  [[ "$(stat -c %s "$pack" 2>/dev/null || true)" == 115250943691 ]] || {
    echo "$pack is missing or the wrong size: run build_pack.py (README)." >&2; exit 1;
  }
  # The door's .env is its template on a first run (it holds no secret).
  [[ -f services/orion-lane-door/.env ]] || cp services/orion-lane-door/.env_example services/orion-lane-door/.env
  scripts/safe_docker_build.sh orion-lane-door --profile hecate up -d --build lane-door-agent-deep
fi
case "${1:-}" in
  stop|down|kill)
    # vLLM uses the same door: clearing old Lapilli containers must not close it on a live lane.
    running orion-hecate-vllm-host || scripts/safe_docker_build.sh orion-lane-door --profile hecate stop lane-door-agent-deep || true
    ;;
esac
exec scripts/safe_docker_build.sh orion-lapilli-host --compose-file docker-compose.hecate.yml "$@"
