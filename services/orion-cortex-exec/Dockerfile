FROM python:3.12-slim

WORKDIR /app

# Core utilities (minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    wget \
    jq \
    iputils-ping \
    iproute2 \
    dnsutils \
    netcat-traditional \
    redis-tools \
    procps \
    lsof \
    strace \
    tree \
    less \
    vim-tiny \
    nano \
    git \
    openssh-client \
    build-essential \
    python3-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Keep /usr/sbin on PATH for non-root tools. Disk health (smartctl/nvme) runs on the host now:
# scripts/ops/orion_disk_health_snapshot.py (safe-sandbox spec D4).
ENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV PYTHONUNBUFFERED=1

# Upgrade pip
RUN pip3 install --no-cache-dir --upgrade pip

# Copy requirements early for layer caching
# (explicit path since build context = repo root)
COPY services/orion-cortex-exec/requirements.txt ./requirements.txt

# Install service dependencies
RUN pip3 install --no-cache-dir -r requirements.txt

# copy schemas into the container
COPY orion /app/orion

# Substrate config (repair-pressure v2 weights, etc.)
COPY config/substrate /app/config/substrate

# Autonomy config (signal->drive map for AutonomyStateV2 reducer)
COPY config/autonomy /app/config/autonomy

# Copy rest of hub service code
COPY services/orion-cortex-exec /app


# This CMD is now passed as an argument to the ENTRYPOINT script
# We keep app/main.py (FastAPI) for local debugging, but production is bus-first.
CMD ["python", "-m", "app.main"]
#CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8070"]
