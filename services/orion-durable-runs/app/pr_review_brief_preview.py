"""Sync body-map preview for one open PR.

Hub calls ``GET /body-map-preview/{pr_number}`` while it builds a round-up prompt. This fetches
the full GitHub file list and the head SHA (public API, same client style as the field-note
poll), then runs the shared mapper. A failure returns empty ``organ_ids`` so Hub tells Orion
``organs: NONE``. It does not write a ledger.

Call budget: one ``pull`` plus up to 30 file pages (100 files each) per preview. The public
client is unauthenticated (60 requests an hour per IP). Hub stores ``files`` and the head on
the pending row. The write uses that list and does not call GitHub again. A preview failure
is the ``error`` field and the ``body_map_preview_failed`` log. A write failure is
``body_change_review_event.reason``.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

logger = logging.getLogger("orion-durable-runs.pr_review_brief_preview")

# GitHub's own cap is 3000 files (30 pages of 100). One page is the field-note poll's classifier,
# and it is not enough here: the brief checks pr_diff refs against the full list.
_PAGE = 100
_MAX_PAGES = 30


def files_and_head(github: Any, pr_number: int) -> tuple[list[str], str]:
    """``(paths, head sha)`` from a client with ``pull`` and ``_get`` (``GitHubPublic``).

    Pages until a short page. ``github.repo`` is the ``owner/name`` the file URL needs.
    """
    number = int(pr_number)
    pull = github.pull(number)
    if not isinstance(pull, dict):
        raise RuntimeError(f"pull #{number}: no object")
    sha = str(((pull.get("head") or {}).get("sha") or ""))
    paths: list[str] = []
    for page in range(1, _MAX_PAGES + 1):
        batch = github._get(f"/repos/{github.repo}/pulls/{number}/files?per_page={_PAGE}&page={page}")
        if not isinstance(batch, list):
            raise RuntimeError(f"files of #{number}: no list")
        for item in batch:
            name = str((item or {}).get("filename") or "")
            if name:
                paths.append(name)
        if len(batch) < _PAGE:
            break
    else:
        logger.warning("body_map_preview_file_list_capped pr=%s pages=%s", number, _MAX_PAGES)
    return paths, sha


def _dump(entry: Any) -> dict:
    if hasattr(entry, "model_dump"):
        return entry.model_dump(mode="json")
    return dict(entry)


def _organ_ids(body: list[dict]) -> list[str]:
    out: list[str] = []
    for entry in body:
        oid = entry.get("organ_id")
        if oid and oid not in out:
            out.append(str(oid))
    return out


def publish_atlas_env(uri: str | None = None, graph: str | None = None, pg_dsn: str | None = None) -> None:
    """Copy Falkor and read-only Postgres settings into the process environment when not already set.

    The live atlas reads ``os.environ``. Compose sets these keys. A process that only
    loaded Settings from ``.env`` would otherwise map every service path as unavailable
    or fall back to ``docker exec`` for Postgres.
    """
    import os

    if uri and str(uri).strip() and not os.environ.get("FALKORDB_URI"):
        os.environ["FALKORDB_URI"] = str(uri).strip()
    if graph and str(graph).strip() and not os.environ.get("FALKORDB_BUS_GRAPH"):
        os.environ["FALKORDB_BUS_GRAPH"] = str(graph).strip()
    if pg_dsn and str(pg_dsn).strip() and not os.environ.get("ORION_MESH_EDGE_PG_DSN"):
        os.environ["ORION_MESH_EDGE_PG_DSN"] = str(pg_dsn).strip()


def _empty(error: str) -> dict:
    # A failed call has no file list. ``error`` is that failure. ``atlas_unavailable``
    # stays false: this was not an atlas read. A caller that looks past ``error``
    # still has an empty file list, which Hub does not treat as "touches nothing."
    return {
        "files": [], "mapped_head_sha": "", "body_map": [], "organ_ids": [],
        "atlas_unavailable": False, "error": error,
    }


def preview_pr(
    pr_number: int,
    *,
    repo: str,
    root: str | None = None,
    enabled: bool = True,
    github: Any = None,
    mapper: Callable[[list[str]], list] | None = None,
) -> dict:
    """``{files, mapped_head_sha, body_map, organ_ids}``. ``error`` is set when the call did not run.

    ``github`` and ``mapper`` are injection points for tests. Live, ``github`` is the public client
    and ``mapper`` is ``orion.dig.body_map.map_changed_paths``.
    """
    if not enabled:
        return _empty("disabled")
    try:
        if github is None:
            from app.pr_field_note_poll import GitHubPublic

            github = GitHubPublic(repo)
        files, sha = files_and_head(github, int(pr_number))
        if mapper is None:
            from orion.dig.body_map import map_changed_paths

            mapped = map_changed_paths(files, root=root)
        else:
            mapped = mapper(files)
        body = [_dump(entry) for entry in mapped]
        # Empty files are not an atlas failure. Hub sees files [] and does not say
        # the atlas is down, and it does not say the pull request touches nothing.
        atlas_down = bool(getattr(mapped, "atlas_unavailable", False))
        return {
            "files": files,
            "mapped_head_sha": sha,
            "body_map": body,
            "organ_ids": _organ_ids(body),
            "atlas_unavailable": atlas_down,
            "error": None,
        }
    except Exception as exc:
        logger.warning("body_map_preview_failed pr=%s error=%s", pr_number, exc)
        return _empty(f"{type(exc).__name__}: {exc}"[:300])
