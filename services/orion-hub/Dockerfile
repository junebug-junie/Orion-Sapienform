FROM ouestware/gephi-lite@sha256:cdbec4b88fbb7e261d45436e8eb0c63bc0384f1020c001fd290dc6ff1eb08d6f AS gephi_lite

FROM nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04

ARG INSTALL_DEV_DEPS=false

WORKDIR /app

# Install Python + tools + network utilities + Docker CLI/Compose plugin
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    gnupg \
    python3 \
    python3-pip \
    build-essential \
    python3-dev \
    pkg-config \
    libavformat-dev \
    libavcodec-dev \
    libavdevice-dev \
    libavutil-dev \
    libswscale-dev \
    libswresample-dev \
    redis-tools \
    netcat-traditional \
    iputils-ping \
    git \
    openssh-client \
    && install -m 0755 -d /etc/apt/keyrings \
    && curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc \
    && chmod a+r /etc/apt/keyrings/docker.asc \
    && printf "Types: deb\nURIs: https://download.docker.com/linux/ubuntu\nSuites: %s\nComponents: stable\nArchitectures: %s\nSigned-By: /etc/apt/keyrings/docker.asc\n" \
         "$(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")" \
         "$(dpkg --print-architecture)" \
         > /etc/apt/sources.list.d/docker.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
         docker-ce-cli \
         docker-buildx-plugin \
         docker-compose-plugin \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/* \
    && git config --global --add safe.directory '*' \
    && git config --global user.name "Orion FCC" \
    && git config --global user.email "353038244+orion-sapienform@users.noreply.github.com"

# Upgrade pip
RUN pip3 install --no-cache-dir --upgrade pip

# Copy requirements early for layer caching
COPY services/orion-hub/requirements.txt ./requirements.txt
COPY requirements-dev.txt /tmp/requirements-dev.txt

# Install service dependencies
RUN pip3 install --no-cache-dir -r requirements.txt
RUN if [ "${INSTALL_DEV_DEPS}" = "true" ]; then pip3 install --no-cache-dir -r /tmp/requirements-dev.txt; fi

# copy schemas into the container
COPY orion /app/orion

# Self-sense loads this at import (orion/evals/self_sense.py: FIELD_TOPOLOGY_PATH
# is parents[2]/config/field/..., which is /app inside this image). Curiosity's
# tick calls that import before a normal investigation. Without the file the
# tick dies and the loop retries the same miss. Same COPY the field digester
# already uses; do not rely on the /repo mount.
COPY config/field /app/config/field
# The organ registry: the day letter's gather reads the daily organ roundup (orion/dig/organs.py), which
# enumerates organs from it (orion/integration/organs.py: parents[2]/config/integration, /app here).
# Same COPY orion-durable-runs uses.
COPY config/integration/organs.yaml /app/config/integration/organs.yaml
# The Mind view (scripts/mind_view_routes.py): the map, and which service writes each table it draws.
COPY config/mind_view/mind_map.yaml /app/config/mind_view/mind_map.yaml
COPY config/integration/postgres_table_writers.yaml /app/config/integration/postgres_table_writers.yaml
# Act-open helper (orion/grammar/output_used_families.py): hub.world_pulse_read and hub.retro_watch bet output_used
# only when this file is in the image; without it they silently open artifact_produced.
COPY config/grammar/output_used_families.yaml /app/config/grammar/output_used_families.yaml
# The GPU pool's route table: a game line (scripts/retro_commentary.py) reads the priority a held turn's calls ask
# for and refuses to run if it were ever `interactive` (game company patch 3, spec section 4).
COPY config/gpu_pool.yaml /app/config/gpu_pool.yaml
# The experiment hold on world pulse reading (orion/world_pulse_read/run_cap_hold.py). Without it, no key is obeyed.
COPY config/physiology/run_cap_overrides.yaml /app/config/physiology/run_cap_overrides.yaml
COPY config/projects /app/config/projects
# Wonder sittings: the questions Orion can be offered, and the voices and challenges (orion/curiosity/wonder_sitting.py,
# wonder_anchors.py). Without them the wonder step raises inside curiosity's tick, and the lines after it do not run.
COPY config/curiosity /app/config/curiosity
RUN python3 -c "from orion.curiosity.wonder_sitting import THREADS_PATH; from orion.curiosity.wonder_anchors import load_anchors; assert THREADS_PATH.exists() and load_anchors()['voices']"
# Orion's own pronouns line in WHO YOU ARE (orion/harness/prefix.py -> orion/person_model/person.py, which
# resolves people.yaml as /app/config/person_model/people.yaml). Without the file the line is left out of every turn.
COPY config/person_model/people.yaml /app/config/person_model/people.yaml
# Orion's bill of rights (evolving self Patch 1): self_now_gather reads article titles from it at kickoff.
COPY docs/charter/orion-bill-of-rights.md /app/docs/charter/orion-bill-of-rights.md

# Hashed words that must never reach the public board (scripts/consult_tickets.py). Without it no
# consult ticket is filed.
COPY config/privacy/personal_terms.sha256 /app/config/privacy/personal_terms.sha256
# Fails the build, not the turn, when the line cannot be built from what this image holds.
RUN python3 -c "from orion.person_model.person import own_pronouns_line as f; line = f(); assert line, 'no own-pronouns line'; print(line)"

# Vendor autonomy-gate pure helpers for Hub Drives Analytics (avoids relying solely
# on the repo volume mount for ORION_REPO_ROOT=/repo).
COPY scripts/analysis/measure_autonomy_gate.py /app/vendor/measure_autonomy_gate.py

# Copy rest of hub service code
COPY services/orion-hub /app

# Unmodified GPLv3 Gephi Lite distribution, served through Hub's network boundary.
COPY --from=gephi_lite /var/www/html/ /app/gephi-lite/

# Copy the new entrypoint script into a standard location
COPY services/orion-hub/entrypoint.sh /usr/local/bin/entrypoint.sh

# Make the script executable
RUN chmod +x /usr/local/bin/entrypoint.sh

# Set the entrypoint script to be executed when the container starts
ENTRYPOINT ["entrypoint.sh"]

EXPOSE 8080

CMD ["uvicorn", "scripts.main:app", "--host", "0.0.0.0", "--port", "8080"]
