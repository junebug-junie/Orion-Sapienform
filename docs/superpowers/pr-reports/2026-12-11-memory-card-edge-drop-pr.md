## Why this exists

Approving a memory draft is supposed to link a feeling to the situation it belongs to. That link was dropped when the feeling had no id, or when the id was a web address. The live link table is still empty, because no approved draft has been stored and no operator has added a link by hand.

## The broader arc

This belongs to the memory graph annotator. An operator approves a draft, and the projector writes memory cards plus the links between them. The design is `docs/superpowers/specs/2026-05-02-memory-graph-annotator-hub-design.md`. Searched `docs/superpowers/specs/` and issue #4898. No separate epic ticket.

## What came before

The projector landed with the memory-graph library. GitHub has no pull request number on that commit. Later Hub work built the suggest and approve screens on that library: PR #515 added the draft preview, PR #551 added a suggest fallback, PR #577 added suggest escalation, and PR #741 added consolidation drafts. Orion asked why the link table was empty while reviewing PR #4859. That question is issue #4898.

## Related tickets

The live memory-card link table has no rows, while thousands of cards exist. Either a real writer fills it, or the table is retired. This patch keeps the table and stops approve from dropping a link the draft already contains. issue #4898.

Recall does not follow that feeling-to-situation link when it looks at neighboring cards. That choice waits. issue #4992.

A feeling link that still cannot be written is named on the approve response. It is not stored. issue #5018.

## What this changes

After this patch, approving a draft keeps the link from a feeling's card to its situation card when the feeling has no id, or when the id is a web address. Two feelings about the same people keep their own links, including when one trust word has a stray space, or only one of them has an id.

## What this does not do

It does not invent links between people or things that are not cards. It does not fill the live table with old rows. It does not retire the table. The live count is still 0. That count moves only when someone approves a draft that contains a feeling, or an operator adds a link. This run did not do either.

A scratch Postgres on this machine, database `scratch`, stored one link. The feeling id was removed from the Joey fixture first. The stored row is `co_occurs_with`, edge `c31918fa-cb4a-4e9b-afd4-1998259f93ea`, from "Uncertain whether to trust this breed after Joey incident." to "Joey angered Juniper; cats and breed trust uncertain", metadata `{"source": "memory_graph_disposition"}`. That database was removed after the read. The live table was not written.

## Summary

- The projector now matches a node by the same address the graph stored, not by forcing every id back into `urn:uuid`.
- A feeling with no id is found from its holder, its target, and the trust word as stored, spaces included.
- A node already claimed by another feeling's id is not reused.
- A trust word is stored and compared with surrounding spaces removed, so a padded word cannot take another feeling's card.
- When two feelings cannot be told apart, approve logs `memory_graph_disposition_unresolved` and writes no link.
- Tests cover a missing id, a web address, a padded trust word, a missing id next to a feeling that already has an id, and two feelings that differ only by a space.

## Outcome moved

Approve no longer drops the situation link for those drafts. The failure mode was two cards and no edge.

## Current architecture

Approve turns a draft into a small graph, then into memory cards. In the current mode, each situation and each feeling becomes a card. People and things become names on the situation card, not their own cards. The only card-to-card link the projector adds for a feeling is `co_occurs_with`, from the feeling card to the situation card. That lookup compared a rebuilt `urn:uuid` string to the draft id, so a missing id or a web address produced no link.

## Architecture touched

`orion/memory_graph/project.py`, `orion/memory_graph/approve.py`, and the Hub approve route and its page script. No bus channel, schema, or Docker wiring.

## Files changed

- `orion/memory_graph/project.py`: find the feeling node when the id is missing or is a web address, without taking another feeling's node. Log when the node cannot be chosen, and return those rows on the projection.
- `orion/memory_graph/approve.py`: build the graph and the cards from the same entity base in the mapping. Return the unresolved feelings on the approve result and on the preview.
- `orion/memory_graph/draft_sanitize.py`: strip spaces around the trust word before the graph is built.
- `services/orion-hub/scripts/memory_graph_routes.py`: the approve response includes `unresolved`.
- `services/orion-hub/static/js/memory.js`: the approve status line says how many feeling links were not written.
- `tests/test_memory_graph_project.py`: regression tests for the dropped link, the review cases, and the unresolved list.
- `tests/test_memory_graph_approve.py`: a custom entity base still writes the feeling link.
- `tests/test_memory_graph_draft_sanitize.py`: a padded trust word is stored without the spaces.
- `services/orion-hub/tests/test_memory_graph_bridge_ui.py`: the page script mentions the unresolved list.
- `docs/superpowers/pr-reports/2026-12-11-memory-card-edge-drop-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: approve keeps a feeling-to-situation link that the old lookup dropped.
- Compatibility notes: drafts that already used `urn:uuid` still produce the same link. No payload change.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not run, no env key changed
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=/mnt/scripts/Orion-Sapienform-memory-card-edge-producer \
  /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/test_memory_graph_project.py tests/test_memory_graph_approve.py \
  tests/test_memory_graph_json_to_rdf.py -q --tb=short
13 passed

PYTHONPATH=/mnt/scripts/Orion-Sapienform-memory-card-edge-producer \
  /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/test_memory_graph_project.py tests/test_memory_graph_draft_sanitize.py \
  tests/test_memory_graph_approve.py \
  services/orion-hub/tests/test_memory_graph_consolidation_draft_approve.py \
  services/orion-hub/tests/test_memory_graph_bridge_ui.py -q --tb=line
29 passed
```

## Evals run

```text
No eval harness for the memory-graph projector. The gate is the unit tests above.
```

## Docker/build/smoke checks

```text
No image or compose change. Not run.
Live read (no writes), 2026-12-11:
  memory_card_edges = 0
  memory_cards = 2247
  memory_card_history op edge_add = 0
  memory_card_history op edge_remove = 0
  memory_graph_suggest_drafts = 0
  memory_cards with subschema memory_graph = 0
```

## Review findings fixed

- Finding: a trust word with a leading or trailing space could put `co_occurs_with` on the other feeling's card, or drop every link in the group.
  - Fix: strip the trust word in sanitize, and compare both sides with spaces removed. If more than one node still matches, write no link.
  - Evidence: `test_padded_polarity_still_links_its_belief_card` and `test_space_only_polarity_twins_do_not_cross_link` passed.
- Finding: a feeling with no id lost its link when another feeling with an id had the same holder, target, and trust word.
  - Fix: skip nodes already claimed by a draft id, then match the remaining node by the trust word.
  - Evidence: `test_missing_id_keeps_edge_beside_an_identified_disposition` passed.
- Finding: two feelings that cannot be told apart dropped their links with no log line.
  - Fix: log `memory_graph_disposition_unresolved` once per feeling that had a situation and no chosen node. The same rows are returned as `unresolved` on the approve response, and the Hub status line counts them.
  - Evidence: `test_space_only_polarity_twins_do_not_cross_link` expects two log lines and two unresolved rows.
- Finding: the graph was built with the function's default entity base, while the projector read `entity_iri_base` from the mapping. A changed mapping base would miss every node and drop every feeling link.
  - Fix: approve and preview pass that mapping, and its base, into both calls.
  - Evidence: `test_approve_keeps_feeling_link_when_mapping_base_is_not_the_default` and `test_preview_keeps_feeling_link_when_mapping_base_is_not_the_default` passed.
- Finding: the projector-to-store seam had no stored row. The unit test mocks the insert.
  - Fix: approve the Joey fixture, with the feeling id removed, into a scratch Postgres. Leave the live database alone.
  - Evidence: one `co_occurs_with` row, edge `c31918fa-cb4a-4e9b-afd4-1998259f93ea`. The scratch database was removed after the read.

## Restart required

```text
No restart required.
```

The running Hub still has the old projector until that image is rebuilt. This pull request does not deploy.

## Risks / concerns

- Severity: low
- Concern: the live link table is still 0. This patch does not write a row. Two feelings with no ids, the same holder, the same target, and the same trust word still produce no link, because the graph cannot tell them apart. Recall does not walk this link. That is issue #4992. A dropped link is named on the approve response and is not stored. That is issue #5018.
- Mitigation: the table stays. issue #4898 stays open until a real approve writes a row. People and things that are not cards still do not become links.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4980
