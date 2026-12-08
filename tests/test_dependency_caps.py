"""Keep the temporary ``opentelemetry-api`` cap identical everywhere it is declared.

The cap exists because fastapi 0.162.5 fails on every request when
opentelemetry-api 1.46.0 is installed. It is declared in three places, one per
way of installing the API dependencies:

* ``.github/workflows/ci.yml``: what CI installs before running the tests,
* ``requirements.txt``: what ``SETUP.md`` tells a contributor to install,
* ``pyproject.toml``: the ``api`` extra the README tells a user to install.

Raising or removing the cap in one place and forgetting another would leave one
of those three installs broken while the other two pass, so this test fails
unless all three agree. When the cap is removed for good, delete this file in
the same change.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CAP_FILES = (
    REPO_ROOT / ".github" / "workflows" / "ci.yml",
    REPO_ROOT / "requirements.txt",
    REPO_ROOT / "pyproject.toml",
)

# "opentelemetry-api<1.46" in a pip command, a requirements line or a TOML list.
_CAP_RE = re.compile(r"opentelemetry-api(<=?\d+(?:\.\d+)*)")


def declared_caps(text: str) -> set[str]:
    """Return every distinct version cap on opentelemetry-api found in ``text``."""
    return set(_CAP_RE.findall(text))


@pytest.mark.parametrize("path", CAP_FILES, ids=lambda path: path.name)
def test_each_file_declares_exactly_one_cap(path: Path) -> None:
    caps = declared_caps(path.read_text(encoding="utf-8"))
    assert len(caps) == 1, f"{path.name} should declare one opentelemetry-api cap, found {caps}"


def test_all_files_declare_the_same_cap() -> None:
    caps = {path.name: declared_caps(path.read_text(encoding="utf-8")) for path in CAP_FILES}
    distinct = set().union(*caps.values())
    assert len(distinct) == 1, f"opentelemetry-api cap differs between files: {caps}"


def test_declared_caps_ignores_prose_mentions() -> None:
    """A comment naming the package or a version is not a cap."""
    text = "# fails with opentelemetry-api 1.46.0\nopentelemetry-api<1.46\n"
    assert declared_caps(text) == {"<1.46"}
