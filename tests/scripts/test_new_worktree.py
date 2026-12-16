from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "new_worktree.sh"


def test_creates_sibling_worktree_with_correct_branch(primary_repo: Path) -> None:
    proc = subprocess.run(
        ["sh", str(SCRIPT), "feat", "widget"], cwd=primary_repo, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    target = primary_repo.parent / f"{primary_repo.name}-widget"
    assert target.exists()
    branch = subprocess.run(
        ["git", "branch", "--show-current"], cwd=target, capture_output=True, text=True
    ).stdout.strip()
    assert branch == "feat/widget"


def test_rejects_unknown_type(primary_repo: Path) -> None:
    proc = subprocess.run(
        ["sh", str(SCRIPT), "bogus", "widget"], cwd=primary_repo, capture_output=True, text=True
    )
    assert proc.returncode != 0
    assert "type must be one of" in proc.stderr


def test_rejects_unsafe_name(primary_repo: Path) -> None:
    proc = subprocess.run(
        ["sh", str(SCRIPT), "feat", "../escape"], cwd=primary_repo, capture_output=True, text=True
    )
    assert proc.returncode != 0
    assert "name must contain only" in proc.stderr


def test_rejects_when_target_already_exists(primary_repo: Path) -> None:
    (primary_repo.parent / f"{primary_repo.name}-widget").mkdir()
    proc = subprocess.run(
        ["sh", str(SCRIPT), "feat", "widget"], cwd=primary_repo, capture_output=True, text=True
    )
    assert proc.returncode != 0
    assert "already exists" in proc.stderr


def test_warns_on_name_collision_with_existing_worktree(
    repo_with_worktrees: tuple[Path, Path, Path]
) -> None:
    """repo_with_worktrees already has a worktree at .../merged-wt on
    branch feat/merged -- creating a new worktree also named "merged"
    should warn about the existing one, not silently proceed as if no
    related work existed."""
    primary, merged_wt, _ = repo_with_worktrees
    proc = subprocess.run(
        ["sh", str(SCRIPT), "fix", "merged"], cwd=primary, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    assert "warning" in proc.stderr.lower()
    assert "merged" in proc.stderr


def test_helpful_error_when_branch_already_exists(primary_repo: Path) -> None:
    subprocess.run(
        ["sh", str(SCRIPT), "feat", "widget"], cwd=primary_repo, capture_output=True, text=True
    )
    # remove the worktree but leave the branch, mirroring what
    # prune_merged_worktrees.py does (worktree gone, branch left behind)
    target = primary_repo.parent / f"{primary_repo.name}-widget"
    subprocess.run(["git", "worktree", "remove", str(target)], cwd=primary_repo, check=True)

    proc = subprocess.run(
        ["sh", str(SCRIPT), "feat", "widget"], cwd=primary_repo, capture_output=True, text=True
    )
    assert proc.returncode != 0
    assert "already exists" in proc.stderr
    assert "git branch -d" in proc.stderr


def test_branches_from_fresh_origin_main_even_from_a_stale_linked_worktree(primary_repo: Path, tmp_path: Path) -> None:
    """The old script branched from the caller's HEAD and named the folder after the caller's worktree."""
    def git(cwd: Path, *args: str) -> str:
        done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    git(primary_repo, "branch", "-M", "main")
    remote = tmp_path / "remote.git"
    git(tmp_path, "clone", "-q", "--bare", str(primary_repo), str(remote))
    if "origin" in git(primary_repo, "remote").split():
        git(primary_repo, "remote", "remove", "origin")
    git(primary_repo, "remote", "add", "origin", str(remote))
    # Someone else merges: origin/main moves, the primary checkout does not know yet.
    other = tmp_path / "other"
    git(tmp_path, "clone", "-q", str(remote), str(other))
    git(other, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "newer")
    git(other, "push", "-q", "origin", "HEAD:main")
    newest = git(other, "rev-parse", "HEAD")
    linked = tmp_path / "linked-elsewhere"
    git(primary_repo, "worktree", "add", "-q", str(linked), "-b", "feat/stale")

    proc = subprocess.run(["sh", str(SCRIPT), "feat", "gadget"], cwd=linked, capture_output=True, text=True)

    assert proc.returncode == 0, proc.stderr
    target = primary_repo.parent / f"{primary_repo.name}-gadget"
    assert git(target, "rev-parse", "HEAD") == newest
    assert not (primary_repo / ".git" / "FETCH_HEAD").exists(), "another session may be reading FETCH_HEAD"

    # Remote gone: warn, and use the last fetched copy.
    git(primary_repo, "remote", "set-url", "origin", str(tmp_path / "gone.git"))
    proc = subprocess.run(["sh", str(SCRIPT), "feat", "offline"], cwd=linked, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "could not fetch" in proc.stderr
    assert git(primary_repo.parent / f"{primary_repo.name}-offline", "rev-parse", "HEAD") == newest


def test_stacked_work_names_its_base(primary_repo: Path) -> None:
    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["sh", str(SCRIPT), *args], cwd=primary_repo, capture_output=True, text=True)

    def head(cwd: Path) -> str:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True).stdout.strip()

    assert run("feat", "lower").returncode == 0
    lower = primary_repo.parent / f"{primary_repo.name}-lower"
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x"],
                   cwd=lower, check=True)
    assert run("feat", "upper", "feat/lower").returncode == 0
    assert head(primary_repo.parent / f"{primary_repo.name}-upper") == head(lower) != head(primary_repo)
    assert run("feat", "nope", "no/such-branch").returncode != 0
