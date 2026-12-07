FROM python:3.12-slim

WORKDIR /app
COPY services/orion-body-runtime/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY services/orion-body-runtime/app /app/app
# State build validates PhysicalBodyStateV1. Copy only the modules that
# import pulls in (empty package inits plus the three files). Do not copy
# the rest of orion into this image.
COPY orion/__init__.py /app/orion/__init__.py
COPY orion/schemas/__init__.py /app/orion/schemas/__init__.py
COPY orion/schemas/physical_body.py /app/orion/schemas/physical_body.py
COPY orion/embodiment/__init__.py /app/orion/embodiment/__init__.py
COPY orion/embodiment/physical_body_control.py /app/orion/embodiment/physical_body_control.py
COPY orion/body_atlas/__init__.py /app/orion/body_atlas/__init__.py
COPY orion/body_atlas/physical_body_declared.py /app/orion/body_atlas/physical_body_declared.py

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Idle CMD on purpose for bare `docker run` (no devices). Compose on Hermes
# overrides to `app.cli listen` after decided host_reach (#4485) + devices:.
CMD ["python", "-c", "import time; print('orion-body-runtime idle: no serial without host_reach'); time.sleep(86400)"]
