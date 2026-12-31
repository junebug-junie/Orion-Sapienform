FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --upgrade pip

COPY services/orion-thought/requirements.txt ./requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt

COPY services/orion-thought/app ./app
COPY orion ./orion
COPY config/reverie ./config/reverie
# Self-readings (app/self_readings_cue.py) read which body signals may reach a prompt, and their
# value_kind, from the semantic layer's glossary.
COPY config/field ./config/field
# Act-open helper (orion/grammar/output_used_families.py): thought.painting bets output_used only when this file
# is in the image; without it the painting act silently opens artifact_produced.
COPY config/grammar/output_used_families.yaml ./config/grammar/output_used_families.yaml
# The names of what Orion can set for the start of their own runs (app/shown_choice_cue.py).
COPY config/curiosity/shown_settings.yaml ./config/curiosity/shown_settings.yaml

EXPOSE 7155

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7155"]
