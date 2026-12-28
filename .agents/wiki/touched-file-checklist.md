# Orion-specific touched-file checklist

For every task, check whether these need updates.

### Service code

```text
services/<service_name>/app/
services/<service_name>/settings.py
services/<service_name>/requirements.txt
services/<service_name>/README.md
services/<service_name>/tests/
services/<service_name>/evals/
```

### Config

```text
.env
.env_example
services/<service_name>/.env
services/<service_name>/.env_example
services/<service_name>/docker-compose.yml
services/<service_name>/Dockerfile
```

### Contracts

```text
orion/bus/channels.yaml
orion/schemas/registry.py
orion/schemas/
config/integration/organs.yaml
config/mind_view/mind_map.yaml
config/integration/postgres_table_writers.yaml
services/orion-hub/static/js/inner-sky-core.js
```

For organs, event kinds, chronology arcs, Mind view, and Body Atlas, follow [mind-surfaces.md](mind-surfaces.md).

### Runtime and docs

```text
scripts/
docs/
Makefile
README.md
```

Only update what the task requires. But if one of these surfaces is affected, update it in the same changeset.
