"""Tests for ``scripts/check_commit_message.sh``, the first gate ``push.sh`` runs.

The script exists because ``./scripts/push.sh "<commit message>"`` was once run
with the placeholder pasted verbatim, and the commit reached GitHub under that
title. These tests pin three things: the placeholder shapes that are refused,
the honest messages that must keep passing (the check is meant to be narrow),
and that ``push.sh`` consults the script before any step that is slow or that
creates a commit.

The script is run for real under ``bash`` rather than re-implemented in Python,
for the same reason ``test_git_preflight.py`` does: what is being tested is the
shell script's behaviour, and a Python re-derivation of its regexes would only
test the re-derivation.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECK = REPO_ROOT / "scripts" / "check_commit_message.sh"
PUSH = REPO_ROOT / "scripts" / "push.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def check(message: str) -> subprocess.CompletedProcess[str]:
    """Run the script with ``message`` as its one argument, the way push.sh does."""
    return subprocess.run(
        ["bash", str(CHECK), message], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(
    "message",
    [
        "feat: add weekly-revenue rule + gold row",
        "fix typo",
        # Angle brackets inside a real title are fine; only a title that *is*
        # brackets is a placeholder.
        "docs: explain the <WHOLE_TABLE_ONLY> guard",
        # A title of the form <something>: is still a real title because it
        # does not end with ">".
        "<feat>: unusual but written by a person",
        # The default push.sh falls back to when no message is given.
        "chore: update natural-language-to-sql-analyst",
        # Only the title is examined; a body may quote the placeholder, which
        # is exactly what a commit describing this script would do.
        "chore(scripts): refuse placeholder commit messages\n\nRejects '<commit message>'.",
    ],
)
def test_accepts_a_written_message(message: str) -> None:
    result = check(message)
    assert result.returncode == 0, result.stderr
    assert "accepted" in result.stdout


@pytest.mark.parametrize(
    "message",
    [
        # The incident, verbatim.
        "<commit message>",
        # The same with a stray space inside the quotes.
        "  <commit message>  ",
        # Other bracket-only shapes a template might use.
        "<msg>",
        "<feat: describe the change>",
        # A real prefix typed, the placeholder left after it.
        "feat: <commit message>",
        "fix: <message>",
        "Feat: <Commit Message>",
    ],
)
def test_refuses_a_placeholder(message: str) -> None:
    result = check(message)
    assert result.returncode != 0
    assert "placeholder" in result.stderr
    # The error must show the way out, not just the refusal.
    assert './scripts/push.sh "feat:' in result.stderr


@pytest.mark.parametrize("message", ["", "   ", "\n\n"])
def test_refuses_an_empty_message(message: str) -> None:
    result = check(message)
    assert result.returncode != 0
    assert "empty" in result.stderr


def test_refuses_when_given_no_argument_at_all() -> None:
    # `set -u` would otherwise turn a missing $1 into a bash error with no
    # explanation; the script must treat it as an empty message instead.
    result = subprocess.run(
        ["bash", str(CHECK)], capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert "empty" in result.stderr
    assert "unbound variable" not in result.stderr


def test_push_checks_the_message_before_anything_slow_or_irreversible() -> None:
    # Ordering is the point. The message is the cheapest thing to check and the
    # only one that, found wrong after `git commit`, needs history rewritten.
    script = PUSH.read_text(encoding="utf-8")
    check_at = script.index('bash scripts/check_commit_message.sh "$MSG"')
    assert check_at < script.index("bash scripts/git_preflight.sh")
    assert check_at < script.index("scripts/build_sample_db.py")
    assert check_at < script.index("git commit")


def test_push_refuses_the_incident_before_touching_git() -> None:
    """Replay the incident end to end: push.sh itself, with the placeholder.

    push.sh runs in the real repository (it ``cd``s to its own parent), so this
    test relies on the message check being first: a refusal must arrive before
    the git preflight (which would fetch from origin) and long before any
    commit. If the ordering test above ever fails, this one would reach the
    network, which is a second reason to keep the check first.
    """
    result = subprocess.run(
        ["bash", str(PUSH), "<commit message>"], capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert "placeholder" in result.stderr
    assert "Checking git state" not in result.stdout
    assert "Building sample database" not in result.stdout
