# services/orion-docker-door/Dockerfile -- Docker API stays stdlib; A2/D3 side processes use redis+yaml.
FROM python:3.12-slim
WORKDIR /app
COPY services/orion-docker-door/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY services/orion-docker-door/app ./app
# D3 census joins live host_reach reasons to the CI registry (Juniper-only decisions).
COPY config/integration/host_reach.yaml ./config/host_reach.yaml
EXPOSE 2375
CMD ["python3", "-m", "app.supervise"]
