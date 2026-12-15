# Contracts: bus, schemas, integration, cortex

Read this before you change a bus channel, a schema, a producer of Orion's experience, or code that asks a model for text.

## Bus and schema

If a change adds, removes, renames, or changes the meaning of a bus event, channel, schema, or payload, update the contract in the same changeset.

Check and update as needed:

```text
orion/bus/channels.yaml
orion/schemas/registry.py
orion/schemas/
services/<producer>/
services/<consumer>/
```

Contract changes require:

- schema/model update
- registry update
- channel update
- producer test
- consumer test
- fixture update
- README or contract docs update
- smoke or eval proving the event path still works

Do not publish unregistered event shapes.

Do not consume undocumented payload fields.

Do not change payload meaning without making the migration explicit.

### Traps

- **There are two schema registries.** Verify with `resolve()`. A name in `SCHEMA_REGISTRY` alone is a false pass.
- **A new field is not always safe.** A consumer with `extra="forbid"` rejects every message until it is rebuilt, so deploy consumers first. A consumer with `extra="ignore"` drops the field silently.
- **Reply channels need a catalog entry too** (`name:*`), not only the request channel.
- **`XLEN` proves nothing about a pub/sub channel.** It reads 0 forever.
- **`orion-sql-writer` takes `correlation_id` from the envelope.** Set it there, or the row loses its join key.

## Integration gate

Orion is one mind, not a set of organs that share a database. Any change that adds a new producer of Orion experience must do two things in the same patch:

1. **Emit through the experience contract.** The output lands in `temporal_self_event` through a `TemporalSourceKind` and a reader in `temporal_self_sources.py`.
2. **Read the now back.** The organ's next run reads `GET /temporal-self/now` and records its cites with `record_use`.

Register the organ in `config/integration/organs.yaml`. If an organ cannot do one of the two yet, write an exemption with a reason in the same file. A reviewer reads every new exemption.

A new producer of experience is any of: a new family in `config/physiology/families.yaml`, a new `DurableWorkflowV1` value, a new intention source adapter, a new Prime concern source, or a new bus channel that carries an organ's output.

`scripts/check_integration_seam.py` enforces this in CI. Do not argue with it in prose; fix the registry or write the exemption.

## Cortex routing gate

Code that asks a model for text goes through cortex: a `CortexClientRequest` on `orion:cortex:request`, or a `CortexExecRequestPayload` on `orion:cortex:exec:request*`. Then the call is a traced verb on the bus. A direct call to orion-llm-gateway, a model server, or Claude needs an entry in `config/integration/cortex_routing.yaml` with a reason. A new entry must be `decided`, never `unreviewed`. A reviewer reads every new `decided` entry. A `decided` entry also names where it was decided (`ref`: an issue or PR number, or a doc path). Cortex does not carry a caller's GPU pool hold today, and its image pass-through is UNVERIFIED live (#4162); a caller that needs either writes a `decided` entry that says so. `scripts/check_cortex_routing.py` enforces this in CI; `--report` prints who uses cortex and who does not.

### Chosen acts

An act Orion chooses, such as rest, move, look or power, is also a cortex verb, even when no model text is involved. The check above cannot see a missed one. So every design says what goes through cortex, what does not, and why.
