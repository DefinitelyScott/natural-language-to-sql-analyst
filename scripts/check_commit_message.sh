#!/usr/bin/env bash
#
# check_commit_message.sh — refuse a commit message that was never written.
#
# Usage (from anywhere; scripts/push.sh calls it before anything else):
#   bash scripts/check_commit_message.sh "feat: add weekly-revenue rule + gold row"
#
# Exits 0 when the message can go on a public commit, non-zero with a message
# saying what to do otherwise. It refuses:
#
#   1. an empty or whitespace-only message;
#   2. a placeholder copied from instructions instead of being replaced: a
#      first line that is nothing but angle brackets ("<commit message>",
#      "<msg>"), or one that still contains "<commit message>" or "<message>".
#
# Why this exists: the helper was once run as
#   ./scripts/push.sh "<commit message>"
# with the placeholder pasted verbatim from a review summary, and the commit
# reached GitHub under that title. Every other gate in push.sh guards the code
# (the build, the tests, the eval, the git state); none of them reads the
# message, and git itself accepts any non-empty string. Fixing a bad title after
# the push means rewriting published history, which the rest of this repo's
# tooling refuses to do, so the check has to happen before the commit exists.
#
# The check is deliberately narrow. It does not enforce Conventional Commits or
# a minimum length, because the failure it prevents is "the message was never
# written", not "the message could be better": a stricter rule would start
# rejecting honest messages ("fix typo") to catch a problem nobody has had.
# Only the first line is examined, since that is the title GitHub shows; a body
# may quote anything, including these placeholders when describing this script.
set -euo pipefail

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

EXAMPLE='  ./scripts/push.sh "feat: add weekly-revenue rule + gold row"'

MSG="${1-}"

# The title is the first line, with surrounding whitespace ignored so that a
# stray space inside the quotes does not change the verdict.
FIRST_LINE="${MSG%%$'\n'*}"
TITLE="$(printf '%s' "$FIRST_LINE" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"

# 1. Nothing to commit under.
[ -n "$TITLE" ] || fail "commit message is empty. Pass one, e.g.
$EXAMPLE"

# 2a. The whole title is a placeholder: "<commit message>", "<msg>", "<...>".
# A real title that merely mentions brackets ("docs: explain the <WHOLE_TABLE_ONLY>
# guard") does not start with "<" and end with ">", so it passes.
case "$TITLE" in
    \<*\>)
        fail "commit message '$TITLE' is a placeholder, not a message. Say what the
change does, e.g.
$EXAMPLE"
        ;;
esac

# 2b. A real prefix was typed but the placeholder was left in after it
# ("feat: <commit message>").
if printf '%s' "$TITLE" | grep -qiE '<(commit )?message>'; then
    fail "commit message '$TITLE' still contains a placeholder. Replace it with what
the change does, e.g.
$EXAMPLE"
fi

echo "==> Commit message accepted"
