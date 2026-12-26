FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir --upgrade pip
COPY services/orion-body-roam/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
# The build stops here when SQLAlchemy has no driver for a plain postgresql:// address (nothing is connected to).
RUN python -c "from sqlalchemy import create_engine; create_engine('postgresql://x@localhost/x')"

COPY orion /app/orion
COPY services/orion-body-roam /app

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8134"]
