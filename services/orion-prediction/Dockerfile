FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir --upgrade pip
COPY services/orion-prediction/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY orion /app/orion
COPY config/prediction /app/config/prediction
COPY config/energy /app/config/energy
# Which act families an experiment may hold, and for how long (app/experiment_runner.py).
COPY config/physiology/run_cap_overrides.yaml /app/config/physiology/run_cap_overrides.yaml
COPY config/integration/organs.yaml config/integration/postgres_table_writers.yaml /app/config/integration/
COPY services/orion-prediction /app

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8132"]
