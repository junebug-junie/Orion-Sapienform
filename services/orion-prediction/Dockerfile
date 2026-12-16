FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir --upgrade pip
COPY services/orion-prediction/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY orion /app/orion
COPY config/prediction /app/config/prediction
COPY config/energy /app/config/energy
COPY config/integration/organs.yaml config/integration/postgres_table_writers.yaml /app/config/integration/
COPY services/orion-prediction /app

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8132"]
