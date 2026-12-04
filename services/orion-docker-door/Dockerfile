# services/orion-docker-door/Dockerfile -- Docker API stays stdlib; A2 side processes use redis.
FROM python:3.12-slim
WORKDIR /app
COPY services/orion-docker-door/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY services/orion-docker-door/app ./app
EXPOSE 2375
CMD ["python3", "-m", "app.supervise"]
