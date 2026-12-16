# The graph user for orion-explorer

Live since 2026-12-16, about 17:34 UTC, on Juniper's yes. FalkorDB forgets it at a restart (issue #5267).

orion-explorer looks at named things in the concept graph. Today FalkorDB's `default` user has no password and may do everything, so any service that can
reach it can write every graph. This user limits orion-explorer and nobody else. One other login exists, `orion_curiosity`, which Hub sets
again before every run. This user can run one command, `GRAPH.RO_QUERY`, on one graph, `orion_substrate`.

```text
user orion_explorer on resetkeys resetchannels ~orion_substrate -@all +graph.ro_query
```

Part by part: no key but `orion_substrate`; no channels; no command but the read-only graph query. FalkorDB
refuses a `CREATE`, `SET`, `MERGE` or `DELETE` inside `GRAPH.RO_QUERY`, and that is what keeps this login from writing. Do not write the key as
`%R~orion_substrate`: FalkorDB registers `GRAPH.RO_QUERY` as read-write on its key, so that form refuses every look. The `default` user is not changed, so no other service notices.

## To apply

1. Put `EXPLORER_FALKORDB_USER=orion_explorer` and a 48-character hex password in `services/orion-explorer/.env`.
2. One line, from the primary checkout root. The password goes in over stdin as a SHA-256 hash, never on a command line:

```bash
printf 'ACL SETUSER orion_explorer reset on #%s ~orion_substrate -@all +graph.ro_query\n' "$(sed -nE 's|^EXPLORER_FALKORDB_PASSWORD=(.+)$|\1|p' services/orion-explorer/.env | tr -d '\n' | sha256sum | cut -d' ' -f1)" | docker exec -i orion-athena-falkordb redis-cli
```

3. Start orion-explorer again so it logs in.

This needs no restart of FalkorDB. FalkorDB forgets the user when it restarts: its compose file names no ACL file. Then every graph
look is stored as "unavailable" until step 2 is run again. To keep the user across restarts, the next planned restart of FalkorDB can
add an ACL file on its data volume.

## To check

`python3 scripts/check_orion_explorer_graph_live.py`, after step 2 and after every FalkorDB restart. It asks FalkorDB what the user may do
and runs nothing. By hand, as the new user, the first must answer a number and the other three must be refused:

```text
GRAPH.RO_QUERY orion_substrate "MATCH (n) RETURN count(n)"
GRAPH.QUERY orion_substrate "MATCH (n) RETURN count(n)"
GRAPH.RO_QUERY orion_substrate "CREATE (:Tmp)"
GRAPH.RO_QUERY graphiti_temporal "MATCH (n) RETURN count(n)"
```

## To undo

`ACL DELUSER orion_explorer`. The explorer goes on; its graph looks say "unavailable".
