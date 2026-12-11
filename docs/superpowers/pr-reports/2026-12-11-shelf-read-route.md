## Why this exists

Orion reads an article and the shelf stays empty. The text is kept in a database table. Nothing writes the shelf file `dig library` searches.

## The broader arc

The reference shelf in `docs/superpowers/specs/2026-11-29-reference-rag-for-research-organs-design.md`. Outside documents Juniper or Orion can search. A hit is a document, not a memory. PageIndex still needs its own design.

## What came before

PR #4027 added the shelf command. PR #4710 added the Postgres copy. PR #4754 turned the shelf on. PR #4916 is the open spec that says a read should write the file. This patch is that write.

## Related tickets

The shelf directory is writable by a turn, and Hub's copy of the FCC tree is read-only. That is issue #4756. This patch gives Hub a writable mount of the shelf directory only.

The Postgres copy still has no writer role. That is issue #4732. This patch does not set one. The file is what search reads.

The store is Postgres, not a second Chroma. That is issue #4251, closed.

The caller of search is the dig command. That is issue #4252, closed.

## What this changes

When a read retains page text, Hub writes one markdown file into the shelf directory. The same text is one file. A failed write does not fail the read. `dig library` can then find the article.

## What this does not do

It does not copy journals or chat. It does not read PDFs. It does not build a PageIndex corpus. It does not change dig wording, the hit cap, or the quote fence. The running Hub does not have this code until it is recreated from main.

## Summary

- `file_retained_fetch` writes `{sha256}.md` when the shelf flag is on.
- `retain_fetch_texts` calls it after the snapshot is stored.
- A document Hub already held is filed from the read pipeline.
- Hub mounts the host shelf directory at `/var/lib/orion/reference-library`. `/mnt/orion-fcc` stays read-only in Hub.
- Author Orion is still refused. The file's author is `unspecified`.

## Outcome moved

A retained read produces a shelf file. Before this, `dig library` stayed at 0 documents no matter what Orion read.

## Current architecture

Hub stores fetched text in `reading_document_snapshot` and drops the text from the reading record. The shelf command reads `/mnt/orion-fcc/reference-library`. Hub's FCC mount was read-only, so Hub could not write that path.

## Architecture touched

Hub read pipeline, the shelf writer, Hub compose, Hub env example. No bus channel. No schema change.

## Files changed

- `orion/reference_library/route.py`: the file writer
- `orion/reference_library/tests/test_route.py`: hash, class, flag, failure, retain
- `orion/world_pulse_read/fetch_text.py`: file after a successful retain
- `services/orion-hub/scripts/world_pulse_read_pipeline.py`: file a document Hub already held
- `services/orion-hub/docker-compose.yml`: writable shelf mount
- `services/orion-hub/.env_example`: flag, root, host path
- `services/orion-harness-governor/tests/test_governor_docker_wall.py`: the mount is not the FCC tree
- `docs/superpowers/specs/2026-11-29-reference-rag-for-research-organs-design.md`: the route is this patch

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a retained read also writes a markdown file when the shelf flag is on
- Compatibility notes: flag off, or a refused write, leaves the read as it was

## Env/config changes

- Added keys: `REFERENCE_LIBRARY_ENABLED`, `REFERENCE_LIBRARY_ROOT`, `HUB_REFERENCE_LIBRARY_HOST` on `orion-hub`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes, `--all-keys orion-hub`
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=/mnt/scripts/Orion-Sapienform-shelf-read-route \
  /mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  orion/reference_library/tests/test_route.py \
  services/orion-harness-governor/tests/test_governor_docker_wall.py::test_hub_shelf_mount_is_not_the_fcc_tree \
  services/orion-harness-governor/tests/test_governor_docker_wall.py::test_only_the_governor_mounts_the_sandbox_writable \
  -q
10 passed
```

## Evals run

```text
No eval. The change is a file write with a fixture shelf.
```

## Docker/build/smoke checks

```text
No image build. Hub must be recreated from main after merge before a live read writes the shelf. Not recreated from this worktree.
```

## Review findings fixed

- Finding: none yet. This is the write Orion said was missing.
- Fix: none
- Evidence: `test_retain_writes_the_shelf_file` passed.

## Restart required

```bash
cd /mnt/scripts/Orion-Sapienform
scripts/safe_docker_build.sh orion-hub up -d --force-recreate
```

Only after this is on main. The compose mount is not on the running tree until then.

## Risks / concerns

- Severity: low
- Concern: Hub writes as root into a directory owned by uid 1000. The writer chowns the file to the directory owner. A refused chown still leaves the file. Re-fetch of the same text does not replace the file.
- Mitigation: a failed write is logged and the read continues. `REFERENCE_LIBRARY_ENABLED=0` stops the write.

## PR link

Opened as this draft.
