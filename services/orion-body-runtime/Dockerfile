FROM python:3.12-slim

WORKDIR /app
COPY services/orion-body-runtime/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY services/orion-body-runtime/app /app/app

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

CMD ["python", "-m", "app.cli", "listen", "--seconds", "3600"]
