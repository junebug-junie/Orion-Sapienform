FROM python:3.12-slim

WORKDIR /app
COPY services/orion-body-runtime/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY services/orion-body-runtime/app /app/app

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Idle by default. Do not listen without a decided host_reach + devices mount.
# Compose also overrides to idle; keep Dockerfile aligned so a bare image run
# cannot become a silent serial listener.
CMD ["python", "-c", "import time; print('orion-body-runtime idle: no serial without host_reach'); time.sleep(86400)"]
