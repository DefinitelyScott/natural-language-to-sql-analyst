"""Tests for ``scripts/git_preflight.sh``, the guard ``push.sh`` runs first.

Each test builds a throwaway "origin" (a bare repository) and a clone of it under
``tmp_path``, puts the clone into one specific state, and runs the script there.
Real git repositories rather than mocks, because what is being tested is how the
script reads git's own output — a mocked ``git`` would only test the mock.

The case that motivated the script is :func:`test_refuses_when_origin_is_ahead`:
a commit reached GitHub from elsewhere, the local clone never fetched it, and a
commit made on the old base was rejected on push after it already existed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PREFLIGHT = REPO_ROOT / "scripts" / "git_preflight.sh"
PUSH = REPO_ROOT / "scripts" / "push.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("bash") is None,
    reason="needs git and bash",
)

# A fixed identity and no user/system config, so the tests behave the same on a
# developer machine (with its own git config) as on a CI runner (with none).
_GIT_ENV = {
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}


def _env() -> dict[str, str]:
    return {**os.environ, **_GIT_ENV}


def git(cwd: Path, *args: str) -> str:
    """Run one git command in ``cwd`` and return its stdout; raise on failure."""
    done = subprocess.run(
        ["git", *args], cwd=cwd, env=_env(), check=True, capture_output=True, text=True
    )
    return done.stdout


def commit(repo: Path, name: str) -> None:
    """Add a file called ``name`` and commit it."""
    (repo / name).write_text(name, encoding="utf-8")
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", f"add {name}")


def preflight(repo: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(PREFLIGHT)], cwd=repo, env=_env(), capture_output=True, text=True
    )


@pytest.fixture
def origin(tmp_path: Path) -> Path:
    """A bare repository on ``main`` holding one commit."""
    bare = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", "--initial-branch=main", str(bare))
    seed = tmp_path / "seed"
    git(tmp_path, "clone", "-q", str(bare), str(seed))
    git(seed, "checkout", "-q", "-b", "main")
    commit(seed, "first.txt")
    git(seed, "push", "-q", "origin", "main")
    return bare


@pytest.fixture
def clone(tmp_path: Path, origin: Path) -> Path:
    """A working clone of ``origin``, in sync with it."""
    path = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(origin), str(path))
    return path


def test_passes_when_in_sync(clone: Path) -> None:
    result = preflight(clone)
    assert result.returncode == 0, result.stderr
    assert "preflight passed" in result.stdout


def test_passes_with_unpushed_local_commits(clone: Path) -> None:
    # Being ahead is the normal state before a push, not a problem.
    commit(clone, "local.txt")
    result = preflight(clone)
    assert result.returncode == 0, result.stderr


def test_refuses_when_origin_is_ahead(tmp_path: Path, origin: Path, clone: Path) -> None:
    other = tmp_path / "other"
    git(tmp_path, "clone", "-q", str(origin), str(other))
    commit(other, "elsewhere.txt")
    git(other, "push", "-q", "origin", "main")

    # The clone has not fetched, so a local-only comparison would see nothing
    # wrong; the script must fetch to find out.
    result = preflight(clone)
    assert result.returncode != 0
    assert "1 commit(s) behind origin/main" in result.stderr
    assert "git pull --rebase origin main" in result.stderr


def test_refuses_when_diverged(tmp_path: Path, origin: Path, clone: Path) -> None:
    # Ahead *and* behind is the exact rejected-push scenario: both sides grew
    # from the same base.
    other = tmp_path / "other"
    git(tmp_path, "clone", "-q", str(origin), str(other))
    commit(other, "elsewhere.txt")
    git(other, "push", "-q", "origin", "main")
    commit(clone, "local.txt")

    result = preflight(clone)
    assert result.returncode != 0
    assert "behind origin/main" in result.stderr


def test_refuses_on_stale_index_lock(clone: Path) -> None:
    (clone / ".git" / "index.lock").write_text("", encoding="utf-8")
    result = preflight(clone)
    assert result.returncode != 0
    assert "index.lock" in result.stderr


def test_refuses_without_origin(clone: Path) -> None:
    git(clone, "remote", "remove", "origin")
    result = preflight(clone)
    assert result.returncode != 0
    assert "no 'origin' remote" in result.stderr


def test_passes_for_a_branch_not_yet_on_origin(clone: Path) -> None:
    # A first push of a new branch has no origin/<branch> to be behind.
    git(clone, "checkout", "-q", "-b", "feature")
    result = preflight(clone)
    assert result.returncode == 0, result.stderr


def test_push_runs_preflight_before_any_verification() -> None:
    # Ordering is the point: a stale base found after the slow checks — or
    # after `git commit` — is the failure this script exists to prevent.
    script = PUSH.read_text(encoding="utf-8")
    preflight_at = script.index("bash scripts/git_preflight.sh")
    assert preflight_at < script.index("scripts/build_sample_db.py")
    assert preflight_at < script.index("git commit")
