# One trace per chat turn, then retire the signal gateway

**Status:** proposal. Not a spec. No code in this document.
**Asked by:** Juniper, 2026-12-09.
**For:** Claude, to argue with before anyone writes a spec.
**Prior art, do not redo:** `docs/superpowers/specs/2026-05-03-hub-otel-traces-metrics-observability-design.md` and `docs/superpowers/specs/2026-05-02-orion-errors-otel-bus-bridge-design.md`. Those drafts already said Hub deep-links into Grafana, Tempo holds the spans, and a bus correlation id is not an OpenTelemetry trace id. This proposal narrows the first live slice to one chat turn, and it retires the organ-signal gateway those drafts left in place.

Claude's job is to push on the recommendation. A spec, a task list, or a new signal schema is a miss.

## Arsonist summary

The organ-signal gateway should die as it exists. It was built to give Orion one body-sense: rewrite each organ's private report into a level, a trend, and a short family tree, so one hot GPU would count once. That reader never landed in the mind. The one reader that did change Orion's pressure, the drive engine, was deleted on 30 July 2026.

What is left is a live translator and an operator tab. On 9 December 2026 the gateway had been up 17 hours and was healthy on port 8879, talking to the shared bus at `redis://100.92.216.81:6379/0`. Its 30-second window held 16 organs. Biometrics was a real moving picture. Equilibrium's mesh health was about 0.97. The vision line was still a stub at 0.5 and published again inside 5 seconds. The spark line still wears the retired introspector's name, and its source id was a biometrics timestamp. Recall spoke, noted that its parents were missing, and aged out. About a dozen RPC-health copies mostly said "fully healthy" at confidence 0.1, which is the adapter's shape for "nothing happened." The bus catalog still names cortex-exec and concept-induction as listeners. Neither subscribes. The three channels the old drive engine used had zero subscribers.

There are about 100 service directories and 23 hand-written adapters, 6 of them empty stubs. The method could not cover the mesh. Killing the gateway process blanks the Hub Organ Signals tab within about 30 seconds. Chat, memory, recall, equilibrium, and the transport health gate keep running. Equilibrium and the substrate already read the raw RPC health snapshot.

The collector, Tempo, and Grafana that sit in the gateway's compose file are a real pipe, and the gateway is their only application client. The collector rewrites every span's service name to `orion-signal-gateway`, so the picture lies about who did the work. Grafana is wired to Tempo only. The collector already scrapes host metrics onto port 8889, and Grafana does not show them.

**Proposal.** Keep that pipe. Put one OpenTelemetry trace on a chat turn. Hub starts it. The bus envelope's existing trace slot carries the trace id. Cortex-orch, cortex-exec, and the model gateway continue the same trace, under their own service names. Tempo stores the tree. Hub's existing Grafana link opens it. After one real turn shows up that way, stop the gateway container and leave the pipe running.

Do not rebuild organ levels, trends, or parent lists inside the collector. That is the same hand-rolled layer again.

## Current architecture

The gateway (`services/orion-signal-gateway`) subscribes to a wide set of organ channels, runs one adapter per organ, and republishes `OrionSignalV1` on `orion:signals:{organ_id}`. Memory is about 30 seconds, one latest signal per organ. A parent appears in the family tree only if that parent spoke inside that half-minute. The gateway also subscribes to its own output and ignores envelopes it sent itself.

Hub does not call port 8879. `SignalsInspectCache` pattern-subscribes to `orion:signals:*` and serves `/api/signals/active`. The Organ Signals tab and the "View in Organ Signals" button read that cache. If the signal chain for a correlation id is missing, Hub falls back to the cognition-trace cache. At audit time the Hub process had been up about 6 minutes and logged that subscribe at 18:30:40 UTC. Whether the previous Hub process was listening is unknown.

The observability stack is three containers in the same compose file:

- The collector receives OTLP on 4317 and 4318. Its trace pipeline is receive, batch, stamp `service.name=orion-signal-gateway`, export to Tempo and to a debug log. Its metrics pipeline adds host metrics and exposes Prometheus on 8889.
- Tempo stores traces. Host port 3200.
- Grafana on host port 3001 has one datasource, Tempo. Anonymous login is on.

In this repo, only the gateway sets `OTEL_EXPORTER_OTLP_ENDPOINT`. A bus envelope already has a UUID `correlation_id` and an opaque `trace` dict described as baggage. Cortex often copies the correlation id into a field named `trace_id`. That UUID is not a 32-character OpenTelemetry trace id. A Grafana link built from it finds nothing. The May 2026 Hub note already says so.

These records stay the truth for their own jobs, and this proposal does not fold them into Tempo:

- The full turn, in the cognition-trace table.
- The causal picture of a turn, in the substrate execution trajectory, built from grammar events.
- Transport health, judged from the raw RPC snapshot inside equilibrium.
- Body readings, published by biometrics on their own channel.

`orion-signals` is only the script that starts the mesh. `orion-athena-cocreation-signals` is a different container. Neither is this proposal.

## Missing questions

These are the arguments worth having. A spec should not invent answers to them.

1. **Order.** Stop the gateway now, and let Tempo sit with no application traces until a turn lands? Or land one turn first, then stop the gateway? This proposal prefers the second. The first is honest if the dead translator is the thing Juniper wants gone this week. The Organ Signals tab goes blank either way.
2. **How wide is a turn.** The four hops are Hub, cortex-orch, cortex-exec, and the model gateway. Recall, SQL, spark, and the writers also run during a turn. Putting all of them on the trace makes a true picture and a crowded one. Leaving them off makes a clean picture of the request path and hides where time actually went. Claude should pick a first width and say what a second width would add.
3. **Who continues the trace.** The bus chassis could copy the trace id onto every child envelope, which covers the mesh in one place and also covers services that are not a turn. Doing it only in the four turn services stays small and will drift. The envelope `trace` dict can hold the id without a schema change. Whether that key is `otel_trace_id` or a W3C `traceparent` is a spec question, not a proposal question.
4. **The Organ Signals tab.** After the gateway stops, the tab is an empty shell, except for rare turn-change signals that memory consolidation publishes itself onto `orion:signals:memory_consolidation`. Delete the tab in the same change, leave it dark, or keep it until those direct publishes are gone?
5. **The collector's home.** It currently lives in the gateway compose file, and that file also starts a bundled Redis the gateway is not using. Moving the collector, Tempo, and Grafana to their own compose is cleanup. It is not required to see one turn. Grafana's anonymous login has to be decided before that stack is treated as shared.
6. **Metrics.** Host metrics already reach port 8889. Wiring them into Grafana is a real observability gain and a different project. This proposal leaves them unwired on purpose.

## Proposed schema / API changes

None in this proposal. The envelope already has a trace slot. Hub already builds a Grafana Explore URL from a 32-character trace id. Tempo already stores spans.

A later spec would name the trace-slot key, name which four services must read and write it, and stop the collector from overwriting `service.name`. It would not add a bus channel, an `OrionSignalV1` field, or a Hub table of spans. Hub may store the trace id next to a turn so the link is a lookup. Hub does not store the span tree. The May 2026 note already forbids that.

## Files likely to touch

A spec, not this proposal, would start here:

- `services/orion-signal-gateway/otel/collector-config.yaml` — the processor that stamps every span as the gateway.
- `services/orion-signal-gateway/docker-compose.yml` — collector, Tempo, Grafana, and the gateway container. The gateway is the one to stop. The other three stay.
- The bus envelope trace slot, `orion/core/bus/bus_schemas.py`, only to document the key if a spec decides the chassis owns it.
- Hub, where a chat turn starts, and the three downstream turn services.
- Hub's Organ Signals tab, only if question 4 says to remove it.

## Non-goals

- A new organ-signal schema, adapter, or causal parent list.
- Instrumenting the ~100 services.
- Replacing the cognition-trace table, the grammar trajectory, or equilibrium's health gate with Tempo.
- A metrics board, alerts, or SLOs.
- Hub as a second span store.
- Stopping Tempo, Grafana, or the collector in the same breath as the gateway.
- Choosing a vendor or moving off the local Tempo.

## Acceptance checks

A spec is done when a person can see this, on a live turn, without reading adapter code:

1. One chat turn is one trace in Grafana.
2. The spans are named for Hub, cortex-orch, cortex-exec, and the model gateway. None of them are named `orion-signal-gateway`.
3. Hub's existing Explore link opens that trace.
4. The gateway container is stopped. Chat still answers. Equilibrium still gates from the raw health snapshot.
5. The Organ Signals tab is either gone or honestly empty, and the rare memory-consolidation publish is an explicit leftover, not a surprise.

## Recommended next patch

Fix the collector so it stops rewriting `service.name`. Have Hub emit one span for one real chat turn into the collector that already exists. Open it in Grafana from Hub's link. Stop there.

Do not move the compose file in that patch. Do not delete the gateway in that patch. Do not add a second hop until the first span has a true service name and a working link. The gateway keeps running, unused by the new span, until that proof exists. Then stop the one container.
