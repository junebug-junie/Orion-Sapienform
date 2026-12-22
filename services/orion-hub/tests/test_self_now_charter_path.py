"""self.now reads the charter path without crashing inside the Hub image (see charter_file_path)."""

from pathlib import Path

from scripts.curiosity_investigation import charter_file_path

REL = Path("docs") / "charter" / "orion-bill-of-rights.md"


def test_shallow_image_path_does_not_raise(tmp_path):
    # In the Hub image the module is /app/scripts/curiosity_investigation.py: only 3 parents.
    # Before the fix this raised IndexError and every self.now sitting died before it was recorded.
    missing = tmp_path / "no-repo"
    got = charter_file_path(module_file="/app/scripts/curiosity_investigation.py", repo_root=str(missing),
                           app_root=str(tmp_path / "no-app"))
    assert got == missing / REL


def test_repo_root_wins_when_the_file_is_there(tmp_path):
    charter = tmp_path / REL
    charter.parent.mkdir(parents=True)
    charter.write_text("# Bill of rights\n", encoding="utf-8")
    got = charter_file_path(module_file="/app/scripts/curiosity_investigation.py", repo_root=str(tmp_path))
    assert got == charter


def test_checkout_candidate_used_for_a_deep_module_path(tmp_path):
    charter = tmp_path / REL
    charter.parent.mkdir(parents=True)
    charter.write_text("# Bill of rights\n", encoding="utf-8")
    module = tmp_path / "services" / "orion-hub" / "scripts" / "curiosity_investigation.py"
    got = charter_file_path(module_file=str(module), repo_root=str(tmp_path / "elsewhere"),
                           app_root=str(tmp_path / "no-app"))
    assert got == charter
