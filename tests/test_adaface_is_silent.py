"""Nothing live reads the silent AdaFace face vector (2026-12-23, PR #5835).

docs/superpowers/specs/2026-12-23-face-teaches-body-person-learning-design.md, step 1. Runs on every pull request
(orion-static-gates.yml), so a reader added in any service turns it red. A reader is step 2, and it starts by changing
this list. What it cannot see: ``SELECT *``, or a column name built at run time.
"""

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HOST = "services/orion-vision-host/app/"
CARRIERS = {HOST + f"{n}.py" for n in ("adaface_shadow", "artifacts", "crop_embeddings", "main", "osnet_shadow", "runner", "settings")} | {
    "orion/schemas/vision.py",
    "services/orion-vision-window/app/crops.py",
    "services/orion-vision-window/app/main.py",
    "services/orion-sql-writer/app/vision_crop_persist.py",
    "services/orion-sql-db/manual_migration_vision_adaface_v1.sql",
    "scripts/sql/2026-12-23_grant_orion_readonly_face_supply.sql",
}
# Offline: the scoring scripts and the tests.
OFFLINE = ("/tests/", "/evals/")


def test_only_the_path_that_carries_the_vector_names_it() -> None:
    named = set()
    for root in ("orion", "services", "scripts", "config"):
        for p in (REPO / root).rglob("*"):
            if p.suffix not in (".py", ".js", ".html", ".sql", ".yaml") or "node_modules" in p.parts:
                continue
            rel = p.relative_to(REPO).as_posix()
            if not any(part in rel for part in OFFLINE) and p.is_file() and "adaface" in p.read_text(errors="ignore").lower():
                named.add(rel)
    assert named == CARRIERS
