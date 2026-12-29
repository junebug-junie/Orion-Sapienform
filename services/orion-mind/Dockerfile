# services/orion-mind/Dockerfile
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --upgrade pip

COPY services/orion-mind/requirements.txt ./requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt

COPY services/orion-mind/app ./app
COPY orion ./orion
# The act track-record read (app/prime_loop.py _act_track_bundle, off with ACT_CONSEQUENCE_READERS_LIVE) loads both
# from the checkout root beside orion/, which is /app here. The /repo mount is not on that path.
COPY config/integration/organs.yaml /app/config/integration/organs.yaml
COPY config/grammar/output_used_families.yaml /app/config/grammar/output_used_families.yaml

ENV PORT=6611
EXPOSE 6611

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-6611}"]
