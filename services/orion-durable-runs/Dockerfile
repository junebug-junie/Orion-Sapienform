FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip
# git: the daily reminiscence tick counts main's commits per week in the read-only dig clone
# (app/reminiscence_ledger.py week_for -> orion/body_atlas/reminiscence.py git_commits_in).
# postgresql-client: BodyLensCacheTicker reads live Postgres atlas sources over TCP via ORION_MESH_EDGE_PG_DSN
# (orion_readonly) instead of falling back to `docker exec`.
RUN apt-get update && apt-get install -y --no-install-recommends git postgresql-client && rm -rf /var/lib/apt/lists/*

COPY services/orion-durable-runs/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY orion /app/orion
COPY config/reverie/visual_baseline.v1.yaml /app/config/reverie/visual_baseline.v1.yaml
# app/self_sense_graph.py imports orion.evals.self_sense_runner, which
# transitively imports orion.evals.self_sense -- that module reads this file
# at IMPORT time (module-scope FIELD_NODE_IDS), and self_sense_graph.py is
# itself imported eagerly at DurableRunner.__init__ (building the self-sense-
# eval graph). Without this line the container fails to boot at all the
# first time this workflow is registered -- caught here, before merge, by
# the exact same root cause that crashed orion-hub in production the same
# day (missing this file's copy there too; same fix, see that Dockerfile).
COPY config/field /app/config/field
# Stage 4.5: a run's GPU pool hold is placed by its route's class (orion.gpu_pool.config reads
# /app/config/gpu_pool.yaml: routes -> class, and hold_lease_ttl_sec for the heartbeat check).
COPY config/gpu_pool.yaml /app/config/gpu_pool.yaml
# Body economy Patch B2: heat sensitivities as data (written by fit_heat_sensitivity.py --write-config).
COPY config/physiology/heat_sensitivity.yaml /app/config/physiology/heat_sensitivity.yaml
# Body economy Patch C1: want families (tier, prior weight, deferrable window, lanes) for /physiology/bid.
COPY config/physiology/families.yaml /app/config/physiology/families.yaml
# Act-open helper (orion/grammar/output_used_families.py): dream.day runs open as actor dream.cycle, which bets
# output_used only when this file is in the image; without it they silently open artifact_produced.
COPY config/grammar/output_used_families.yaml /app/config/grammar/output_used_families.yaml
# Attention patch 3d: the market's consent gate (acts that are hard to put back, and who agreed).
COPY config/physiology/consent.yaml /app/config/physiology/consent.yaml
COPY config/attention_win_test.json /app/config/attention_win_test.json
# Pinned per-host rest watts: GET /physiology/report hosts/unit_costs measure above this (PR #2992).
COPY config/physiology/rest_body.yaml /app/config/physiology/rest_body.yaml
# Orion's now (integration patch 1): the organ registry (which organ each experience belongs to, and
# each kind's salience magnitude) read by orion/temporal_self/now.py for /temporal-self/now and salience.
COPY config/integration/organs.yaml /app/config/integration/organs.yaml
# Rhythm Layer A1: the clock registry. GET /rhythm/clocks and the measure loop
# load config/rhythm/clocks.yaml beside gpu_pool.yaml. Without this COPY the
# live container has no /app/config/rhythm and the registry fails to load.
COPY config/rhythm /app/config/rhythm
# Hecate project sessions (spec 2026-12-16 section 5, part 3): one config file for all limits.
COPY config/projects /app/config/projects
# Personal-terms denylist for core-page [[slug]] wiki-link screening (orion/memory/pages/fold.py).
COPY config/privacy/personal_terms.sha256 /app/config/privacy/personal_terms.sha256
COPY services/orion-durable-runs /app

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8121"]
