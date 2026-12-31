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

It does not copy journals or chat. It does not read PDFs. It does not build a PageIndex corpus. It does not change the hit cap or the quote fence. The list and the hit line now name the form (`tool_digest`, `source_text`, or `unknown`). The running Hub does not have this code until it is recreated from main.

## Summary

- `file_retained_fetch` writes `{sha256}.md` when the shelf flag is on.
- The read pipeline files the seed title on the seed page only. A sibling page keeps the heading from its own URL. `Form:` is on the file and on the `dig library` line. `Source:` is a header, so search does not quote the URL.
- A repo path, a worktree path, or a shelf root inside those trees is refused.
- Hub mounts the host shelf directory at `/var/lib/orion/reference-library`. `/mnt/orion-fcc` stays read-only in Hub.
- Author Orion is still refused. The file's author is `unspecified`. The fetch does not carry an author.

## Outcome moved

A retained read produces a shelf file. Before this, `dig library` stayed at 0 documents no matter what Orion read.

## Current architecture

Hub stores fetched text in `reading_document_snapshot` and drops the text from the reading record. The shelf command reads `/mnt/orion-fcc/reference-library`. Hub's FCC mount was read-only, so Hub could not write that path.

## Architecture touched

Hub read pipeline, the shelf writer, Hub compose, Hub env example. No bus channel. No schema change.

## Files changed

- `orion/reference_library/route.py`: the file writer
- `orion/reference_library/shelf.py`: form on the document, source line skipped
- `orion/reference_library/tests/test_route.py`: hash, class, flag, failure, retain
- `orion/dig/library.py`: the list and the hit line name the form
- `orion/world_pulse_read/fetch_text.py`: retain stores the snapshot and does not write the shelf
- `services/orion-hub/scripts/world_pulse_read_pipeline.py`: seed title on the seed URL, form, refuse a repo path
- `services/orion-hub/tests/test_shelf_read_route.py`: the pipeline filing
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
  orion/reference_library/tests/test_store.py \
  orion/dig/tests/test_library_cmd.py \
  -q
40 passed

PYTHONPATH=/mnt/scripts/Orion-Sapienform-shelf-read-route/services/orion-hub:/mnt/scripts/Orion-Sapienform-shelf-read-route \
  /mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  services/orion-hub/tests/test_shelf_read_route.py -q
2 passed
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

- Finding: a document path inside the repo was filed, the seed title was dropped, and the writer did not check the shelf root.
- Fix: refuse those paths, pass `seed.title` for the seed URL only, label `Form:`, and run the same root check search uses.
- Evidence: `test_repo_file_is_refused`, `test_seed_title_is_the_heading`, `test_root_inside_the_repo_is_refused`, `test_retain_stores_the_snapshot_and_does_not_file`.
- Finding: `Source:` became its own passage, every same-site page inherited the seed title, and `Form:` never reached a citation. The risk note said the running FCC tree was still writable.
- Fix: skip `Source:` as a header, title only the seed URL, put `form` on the document and the dig line, and record that the live mount is already read-only.
- Evidence: `test_arxiv_file_is_a_paper_and_search_finds_it`, `test_seed_title_stays_on_the_seed_url`, `test_a_file_without_form_reads_as_unknown`.
- Finding: blank lines between header fields pushed `Source:` past the six-line window, so the hand-placed paper quoted its extraction note as passage 1.
- Fix: header fields count until the first prose line. A `Source:` line later in the paper stays quotable.
- Evidence: `test_blank_lines_between_header_fields_do_not_quote_the_source`. Loaded the live file: a search for `pypdf` is `no_hits`.

## Restart required

```bash
cd /mnt/scripts/Orion-Sapienform
scripts/safe_docker_build.sh orion-hub up -d --force-recreate
```

Only after this is on main. The compose mount is not on the running tree until then.

## Risks / concerns

- Severity: low
- Concern: Hub writes as root into a directory owned by uid 1000. The writer chowns the file to the directory owner. A refused chown still leaves the file. Re-fetch of the same text does not replace the file. The running Hub already mounts `/mnt/orion-fcc` read-only (checked 2026-12-11: the mount is `rw=false`, and a write probe returned "Read-only file system"). Recreate does not change that. The shelf mount arrives when this PR is on main.
- Mitigation: a failed write is logged and the read continues. `REFERENCE_LIBRARY_ENABLED=0` stops the write.

## PR link

Opened as this draft.
