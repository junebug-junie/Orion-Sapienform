FROM python:3.12-slim

# Explore-talk (spec 2026-12-11) shells out to arecord/aplay inside the container;
# slim has no ALSA utils. The sound devices themselves come from compose devices:
# (/dev/snd, decided host_reach #5092). Hermes-only service.
RUN apt-get update \
    && apt-get install -y --no-install-recommends alsa-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY services/orion-body-runtime/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
# Shared contracts: PhysicalBodyStateV1 / OutcomeV1, control-owner resolver,
# declared Atlas facts, bus envelope.
COPY orion /app/orion
COPY services/orion-body-runtime/app /app/app

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Idle CMD on purpose for bare `docker run` (no devices). Compose on Hermes
# overrides to `app.cli run` after decided host_reach (#4485) + devices:.
CMD ["python", "-c", "import time; print('orion-body-runtime idle: no serial without host_reach'); time.sleep(86400)"]
