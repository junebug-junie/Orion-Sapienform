# Contracts: bus, schemas, integration, cortex

Read this before you change a bus channel, a schema, a producer of Orion's experience, anything an organ does, or code that asks a model for text.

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

Orion is one mind, not a set of organs that share a database. Any change that adds a new producer of Orion experience must do three things in the same patch:

1. **Emit through the experience contract.** The output lands in `temporal_self_event` through a `TemporalSourceKind` and a reader in `temporal_self_sources.py`.
2. **Read the now back.** The organ's next run reads `GET /temporal-self/now` and records its cites with `record_use`.
3. **Act under its own name.** What the organ chooses to do is an act in `grammar_acts`: `build_act` in `orion/grammar/acts.py`, with an actor of its own. List the actor in the organ's `acts`.

Register the organ in `config/integration/organs.yaml`. If an organ cannot do one of the first two yet, write an exemption with a reason in the same file. For acts there are two reasons, and an organ has exactly one of `acts`, `exempt_acts` and `owed_acts`:

- `exempt_acts`: it never chooses anything. It measures, feels or folds. This is the only way out for a new organ.
- `owed_acts`: it does choose, and files no act yet. This list only shrinks. CI refuses it on an organ that did not already owe acts.

A new act has no row until it is deployed and has run. Give its actor an `unproven_acts` entry (`until` and `why`) in the same change, or the ladder watch raises a card. After the date it raises one too, and quotes the `why`. Remove the entry after the first row. When you delete or rename an act that has rows, move its old actor to the organ's `retired_acts` (`last` and `why`).

A reviewer reads every new exemption.

A new producer of experience is any of: a new family in `config/physiology/families.yaml`, a new `DurableWorkflowV1` value, a new intention source adapter, a new Prime concern source, or a new bus channel that carries an organ's output.

`scripts/check_integration_seam.py` enforces this in CI. `scripts/check_substrate_ladder_liveness.py` checks the acts against the database every 10 minutes and raises one Hub card when something new does not match. Each run leaves a row in `orion_ladder_watch_run`, which Orion can read: the verdict, and the organs that still owe acts. Do not argue with it in prose; fix the registry or write the exemption.

For Inner Sky colors, chronology arc vs. experience-only classification, Mind-view placement/joins, and Body Atlas declarations (Rules 8–11), see [mind-surfaces.md](mind-surfaces.md).

## Cortex: organ activity and model calls

Cortex is not only for model calls. **Any major act of an organ runs as a cortex verb,** even when no model text is involved. That gives metacognition something to work with: the act has a trace, a record, and a chance for Orion to reflect on it. An act that skips cortex is one Orion cannot easily think about later.

| Goes through cortex | Does not |
|---|---|
| Acts Orion chooses: rest, wake, move, look, power | Heartbeats, body readings, alarms, reflexes |
| Thinking: metacognition, reflection, dreams, journals, reading, curiosity | Prices, bids and GPU placement |
| Reaching out: composing a message, asking Claude | Always-on perception, such as the camera pipeline |
| Any other code that asks a model for text | |

You choose to look. You do not choose to sweat. The left column is the goal; some organs do not do it yet. The full rule and the state of each organ when it was written: "Execution seam" in `docs/superpowers/specs/2026-10-23-organism-body-economy-design.md`.

Every design says what goes through cortex, what does not, and why. Write that before the code. The check below sees only model calls, so a green check does not prove that an act goes through cortex (issue #5216).

A verb is a file in `orion/cognition/verbs/`. `log_orion_metacognition.yaml` is a working example for metacognition.

### The check for model calls

Code that asks a model for text goes through cortex: a `CortexClientRequest` on `orion:cortex:request`, or a `CortexExecRequestPayload` on `orion:cortex:exec:request*`. Then the call is a traced verb on the bus. A direct call to orion-llm-gateway, a model server, or Claude needs an entry in `config/integration/cortex_routing.yaml` with a reason. A new entry must be `decided`, never `unreviewed`. A reviewer reads every new `decided` entry. A `decided` entry also names where it was decided (`ref`: an issue or PR number, or a doc path). Cortex carries a caller's GPU pool hold (`gpu_lease`) and its seat wait (`gateway_pool_wait_sec`, up to 900 s) since PR #5552. Its image pass-through is UNVERIFIED live (issue #4162); a caller that needs that writes a `decided` entry that says so. `scripts/check_cortex_routing.py` enforces this in CI; `--report` prints who uses cortex and who does not.