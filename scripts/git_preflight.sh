#!/usr/bin/env bash
#
# git_preflight.sh — refuse to publish from a git state the push would trip over.
#
# Usage (from anywhere inside the repo; scripts/push.sh calls it first):
#   bash scripts/git_preflight.sh
#
# Exits 0 when it is safe to commit and push, non-zero with a message saying
# what to do otherwise. It checks, in order:
#
#   1. an `origin` remote is configured;
#   2. no stale lock file is sitting in the git directory. A killed git process,
#      or a sandboxed tool that may create files but not delete them, can leave
#      `index.lock` behind, and every later `git add`/`git commit` then dies with
#      "Another git process seems to be running";
#   3. after `git fetch origin`, the current branch is not *behind*
#      `origin/<branch>`. A commit made on a stale base cannot fast-forward, so
#      the push is rejected — but only after the commit already exists locally,
#      leaving two histories to reconcile by hand.
#
# Why run this before the build/test/eval steps rather than just before the
# push: every check here is fast, and failing on them after two minutes of
# verification (or worse, after `git commit`) wastes the run and leaves work to
# undo. Being *ahead* of origin is fine — that is what a push is for.
set -euo pipefail

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

git rev-parse --git-dir >/dev/null 2>&1 || fail "not inside a git repository."

# 1. A remote to push to.
if ! git remote get-url origin >/dev/null 2>&1; then
    fail "no 'origin' remote configured. Set it once with:
  git remote add origin git@github.com:DefinitelyScott/natural-language-to-sql-analyst.git"
fi

# 2. Stale lock files. Only the top-level locks git takes for a commit are
# checked; refs/ locks are short-lived and git reports those itself.
GIT_DIR="$(git rev-parse --git-dir)"
for lock in index.lock HEAD.lock; do
    if [ -e "$GIT_DIR/$lock" ]; then
        fail "found $GIT_DIR/$lock. If no other git process (editor, GUI client,
terminal) is running, it is stale — remove it and re-run:
  rm \"$GIT_DIR/$lock\""
    fi
done

# 3. Not behind origin.
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
[ "$BRANCH" != "HEAD" ] || fail "detached HEAD; check out a branch before publishing."

git fetch --quiet origin || fail "'git fetch origin' failed, so whether origin has
commits you are missing cannot be checked. Fix the connection and re-run."

if git rev-parse --verify --quiet "refs/remotes/origin/$BRANCH" >/dev/null; then
    BEHIND="$(git rev-list --count "HEAD..origin/$BRANCH")"
    if [ "$BEHIND" -gt 0 ]; then
        fail "$BRANCH is $BEHIND commit(s) behind origin/$BRANCH. Bring them in
first, then re-run:
  git pull --rebase origin $BRANCH"
    fi
fi
# A branch with no counterpart on origin yet is a first push: nothing to be
# behind, so it passes.

echo "==> Git preflight passed ($BRANCH is not behind origin)"
