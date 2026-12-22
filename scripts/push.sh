#!/usr/bin/env bash
#
# push.sh — verify, then commit and push the current state of the repo.
#
# Usage:
#   ./scripts/push.sh "feat: add revenue-by-region question pattern"
#   ./scripts/push.sh                # uses a default commit message
#
# It refuses to push unless the sample DB builds, the test suite passes, AND the
# evaluation harness reaches 100% — so a broken or low-quality increment can
# never reach the public repo. Run it from anywhere inside the repo.
#
# Before any of that, two cheap checks refuse to start:
# scripts/check_commit_message.sh rejects a message that is empty or still the
# "<commit message>" placeholder, and scripts/git_preflight.sh rejects a clone
# with no origin, a stale .git lock file, or an origin that has commits this
# clone lacks.
set -euo pipefail

# Move to the repo root (the directory above this script).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

MSG="${1:-chore: update natural-language-to-sql-analyst}"

# The message first: it is the one input the checks below cannot vouch for, and
# a placeholder noticed once the commit exists can only be fixed by rewriting
# history. See scripts/check_commit_message.sh for the incident behind this.
echo "==> Checking commit message"
bash scripts/check_commit_message.sh "$MSG"

# Git state next: a missing remote, a stale lock or a stale base would make the
# push fail *after* the slow checks below (and, for a stale base, after the
# commit). See scripts/git_preflight.sh for why each check exists.
echo "==> Checking git state"
bash scripts/git_preflight.sh

# Prefer the project virtualenv if present, so dependencies (pytest) resolve
# without needing to activate it manually. Override with PYTHON=... if desired.
if [ -z "${PYTHON:-}" ] && [ -x ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
else
    PYTHON="${PYTHON:-python3}"
fi

echo "==> Building sample database"
"$PYTHON" scripts/build_sample_db.py

echo "==> Running test suite"
"$PYTHON" -m pytest -q

echo "==> Running evaluation harness"
"$PYTHON" evals/evaluate.py

# Nothing to do if the working tree is clean.
if git diff --quiet && git diff --cached --quiet; then
    echo "==> No staged or unstaged changes. Pushing any unpushed commits."
else
    echo "==> Staging and committing changes"
    git add -A
    git commit -m "$MSG"
fi

BRANCH="$(git rev-parse --abbrev-ref HEAD)"
echo "==> Pushing $BRANCH to origin"
git push -u origin "$BRANCH"
echo "==> Done."
