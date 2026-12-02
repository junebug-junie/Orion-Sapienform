# Orion-specific touched-file checklist (CLAUDE.md section 16)

Moved verbatim out of `CLAUDE.md` (which loads every turn). Read on demand.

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
```

### Runtime and docs

```text
scripts/
docs/
Makefile
README.md
```

Only update what the task requires. But if one of these surfaces is affected, update it in the same changeset.
