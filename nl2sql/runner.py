"""Safe, read-only execution of generated SQL.

Generated SQL is untrusted, so it passes through three independent layers:

1. :func:`validate` — a string-level check (single statement, SELECT-only, a
   denylist of write/DDL keywords). It runs first because it produces clear,
   specific error messages a user can act on. Its checks read a copy of the SQL
   with comments removed and quoted text blanked (:func:`_scan`), so nothing
   *inside* quotes is ever mistaken for syntax — a filter on the value
   ``'Create'`` is a filter, not a ``CREATE``, and a column aliased
   ``"Last Update"`` is a name, not an ``UPDATE``.
2. An engine-level *authorizer* — SQLite consults a callback for every
   operation while compiling a statement, and anything outside a small
   read-only allowlist is denied. A denylist can only reject what it thought
   to name; the authorizer inverts that, so a construct the regex never
   anticipated (say, ``ATTACH`` reaching the engine through some phrasing the
   pattern misses — which would let a query open *other files on disk*) is
   still refused. ``mode=ro`` protects the target database file, but only the
   authorizer covers the whole engine surface.
3. A wall-clock *deadline*. The first two layers decide whether a query may
   run at all; neither says anything about how long it may run for, and a
   perfectly read-only ``SELECT`` can still be ruinously expensive — an
   accidental cross join is the usual way, and it is exactly the mistake a
   model writing SQL from a schema makes. Left alone it would hold the process
   open indefinitely, which is a denial of service whether or not anyone meant
   it. A progress handler checks the clock while the statement runs and
   cancels it once ``timeout_ms`` has elapsed.

The connection is additionally opened read-only, and results are capped at
``max_rows``.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|"
    r"detach|pragma|vacuum|reindex)\b",
    re.IGNORECASE,
)


class UnsafeQueryError(ValueError):
    """Raised when generated SQL is not a safe, single read-only statement."""


class QueryTimeoutError(RuntimeError):
    """Raised when a query was cancelled for exceeding its execution deadline.

    Deliberately *not* a subclass of :class:`UnsafeQueryError` or of
    ``sqlite3.DatabaseError``. A timeout is not a verdict about the SQL: the
    query may be entirely correct and merely expensive, and the error text says
    nothing a rewrite could act on. Keeping it outside the ``DatabaseError``
    hierarchy is what stops :func:`nl2sql.generator.answer_question` from
    handing it to the repair loop, where a second attempt could be no
    better-informed than the first and would cost another full timeout.
    """


#: Default wall-clock budget for one query, in milliseconds.
#:
#: Every query in the offline catalog answers in single-digit milliseconds
#: against the sample database, so five seconds leaves roughly three orders of
#: magnitude of headroom: a query that reaches this limit is not slow, it is
#: wrong. It is a default rather than a fixed constant because a legitimately
#: long analysis over a larger database is a real use — callers can raise it,
#: or pass ``None`` to opt out.
DEFAULT_TIMEOUT_MS = 5_000

#: SQLite virtual-machine instructions between deadline checks.
#:
#: How finely the deadline is sampled. Small enough that cancellation is prompt
#: even where individual instructions do little work, large enough that the
#: extra ``monotonic()`` calls are lost in the cost of running the query.
_PROGRESS_STEP_INTERVAL = 1_000


#: SQLite action codes a read-only analytics query legitimately needs.
#:
#: - SQLITE_SELECT: the statement (and any subquery) itself.
#: - SQLITE_READ: each table/column access.
#: - SQLITE_FUNCTION: every function call — aggregates (SUM), scalar functions
#:   (strftime, ROUND), and window functions all authorize through this code.
#: - SQLITE_RECURSIVE: WITH RECURSIVE — recursion over data we may already
#:   read adds no new capability, so there is no reason to refuse it.
#:
#: Everything else — writes, DDL, ATTACH, PRAGMA, transaction control — is
#: denied. Allowlisting what a SELECT needs is a much shorter (and safer) list
#: than trying to enumerate everything that must be forbidden.
_ALLOWED_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
)


def _authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger: str | None,
) -> int:
    """SQLite authorizer callback: allow read-only actions, deny the rest.

    Installed on every connection :func:`run` opens. SQLite invokes it while
    *compiling* a statement, so a denied action fails at prepare time with a
    ``DatabaseError('not authorized')`` — before any part of the query runs.
    The unused arguments carry per-action detail (table name, column name);
    this policy is deliberately coarse and decides on the action code alone.
    """
    del arg1, arg2, db_name, trigger  # policy depends only on the action code
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def _install_deadline(conn: sqlite3.Connection, timeout_ms: int) -> list[bool]:
    """Arm a wall-clock deadline on ``conn``; return its "expired" flag.

    SQLite calls the registered progress handler every
    :data:`_PROGRESS_STEP_INTERVAL` virtual-machine instructions and aborts the
    running statement if it returns non-zero. The handler runs on the calling
    thread, between instructions, so this needs no watchdog thread and has no
    race to get wrong: cancellation happens at a point where the engine is
    already prepared to stop. (``Connection.interrupt`` from a second thread is
    the alternative, and it buys nothing here while adding one.)

    The abort surfaces as a generic ``OperationalError``, indistinguishable by
    type from any other execution failure. The returned single-element list is
    how :func:`run` tells them apart: the handler sets it *before* asking for
    the abort, so a truthy flag means this deadline is what failed the query.
    Reading a flag we set ourselves beats matching on SQLite's message text,
    which is not part of its API and is free to change.
    """
    deadline = time.monotonic() + timeout_ms / 1000
    expired = [False]

    def handler() -> int:
        if time.monotonic() < deadline:
            return 0
        expired[0] = True
        return 1

    conn.set_progress_handler(handler, _PROGRESS_STEP_INTERVAL)
    return expired


@dataclass
class QueryResult:
    """A materialized result set, plus whether the row cap cut it short.

    ``truncated`` is True when the query had more rows available than the
    caller's ``max_rows`` allowed. Without that flag a capped result is
    indistinguishable from a complete one, so an export could quietly drop rows
    while still looking like the whole answer. It defaults to False so a result
    constructed by hand (in tests, say) is a complete one unless it says
    otherwise.
    """

    columns: list[str]
    #: Rows as ``sqlite3`` returns them. The cell type is ``Any`` because
    #: SQLite's storage classes are per *value*, not per column: one column can
    #: hand back an int, a float, a str, bytes or None, and with no row factory
    #: configured the driver maps each to whichever Python type fits. Narrowing
    #: this to a union would be a claim the database does not make, and every
    #: consumer here (``output``, the eval harness) stringifies cells anyway.
    rows: list[tuple[Any, ...]]
    truncated: bool = False

    def __len__(self) -> int:
        return len(self.rows)


#: Every way SQLite lets a query quote text, as opening character -> closing one.
#:
#: ``'...'`` is a string literal; the other three quote an *identifier*: ``"..."``
#: is standard SQL, and SQLite also accepts the MySQL and SQL Server spellings.
#: All four matter for the same reason — whatever sits between the quotes is a
#: value or a name, never syntax.
_QUOTES = {"'": "'", '"': '"', "`": "`", "[": "]"}


@dataclass(frozen=True)
class _ScannedSQL:
    """One query in two forms, produced by a single pass of :func:`_scan`.

    ``sql`` is what will be executed: comments removed, quoted text exactly as
    written. ``shadow`` is the same text with everything between a pair of
    quotes (see :data:`_QUOTES`) removed, and is what the string-level checks
    read. The quotes themselves stay, so the shadow keeps the shape of the
    statement: ``WHERE name = 'Create'`` becomes ``WHERE name = ''``.

    The split exists because those checks look for syntax, and quoted text is a
    value or a name. ``WHERE name = 'Create'`` is an ordinary filter; a denylist
    reading the raw text sees a ``CREATE`` and refuses a perfectly safe query.
    Blanking cannot weaken the guarantee, either — the executed SQL is
    unchanged, and SQLite never reads a quoted word as a keyword, so a write
    hidden in quotes is not a write at all.

    ``unclosed`` is the opening character of a quote that is never closed, or
    ``None``. Everything from that quote onward was read as quoted text, so the
    shadow says nothing about it and the query must not be treated as checked.
    """

    sql: str
    shadow: str
    unclosed: str | None = None


def _closing_quote(sql: str, start: int) -> int | None:
    """Return where the quote opened at ``start`` closes, or None if it never does.

    A doubled closing quote is SQLite's escape for that character *inside* the
    quoted text, so ``'it''s'`` is a single literal holding ``it's`` and not two
    adjacent ones — which is why this cannot be a plain :meth:`str.find`. The
    exception is ``[...]``, which has no escape: its first ``]`` always ends it.
    """
    closer = _QUOTES[sql[start]]
    index = start + 1
    while index < len(sql):
        if sql[index] != closer:
            index += 1
        elif closer != "]" and sql[index + 1 : index + 2] == closer:
            index += 2  # an escaped quote: still inside the quoted text
        else:
            return index
    return None


def _scan(sql: str) -> _ScannedSQL:
    """Strip comments and blank quoted text in one left-to-right pass.

    One pass rather than two regexes, because neither job can be decided without
    the other: a ``--`` inside quotes is data, and a quote inside a comment does
    not open anything. The same goes for one kind of quote inside another: the
    apostrophe in ``"Customer's Name"`` is part of a name, so whichever quote
    opens first decides where the span ends. Stripping comments first is what
    truncated ``SELECT 'x -- y' AS label`` to ``SELECT 'x``, which then failed at
    execution with a syntax error about SQL the caller never wrote.

    Both comment forms leave something behind so removal cannot fuse the tokens
    around them: a line comment keeps its newline, and a block comment collapses
    to a single space (``SELECT/*c*/1`` must not become ``SELECT1``). An
    unterminated block comment runs to the end of the input, which is what SQLite
    itself does with one.
    """
    kept: list[str] = []
    shadow: list[str] = []
    unclosed: str | None = None
    index = 0
    length = len(sql)
    while index < length:
        pair = sql[index : index + 2]
        if sql[index] in _QUOTES:
            end = _closing_quote(sql, index)
            if end is None:
                unclosed = sql[index]
                end = length - 1
            kept.append(sql[index : end + 1])
            shadow.append(sql[index] + _QUOTES[sql[index]])
            index = end + 1
        elif pair == "--":
            newline = sql.find("\n", index)
            # Stop *at* the newline rather than past it, so the else branch
            # copies it and the comment cannot join two lines into one token.
            index = length if newline == -1 else newline
        elif pair == "/*":
            close = sql.find("*/", index + 2)
            index = length if close == -1 else close + 2
            kept.append(" ")
            shadow.append(" ")
        else:
            kept.append(sql[index])
            shadow.append(sql[index])
            index += 1
    return _ScannedSQL(
        sql="".join(kept).strip(),
        shadow="".join(shadow).strip(),
        unclosed=unclosed,
    )


def validate(sql: str) -> str:
    """Validate SQL is a single read-only SELECT. Return the cleaned SQL.

    The returned SQL is what :func:`run` executes: comments removed and any
    trailing semicolon dropped, but otherwise the caller's text verbatim. Every
    check below reads the *shadow* instead — the same text with everything in
    quotes blanked — so a value or a name that happens to contain a semicolon or
    a denylisted word is treated as the data it is. The two forms are stripped
    of trailing semicolons in step, which is sound because a quoted semicolon is
    followed by its closing quote, so it is never the last character of either.

    Raises:
        UnsafeQueryError: if the query is empty, leaves a quote unclosed, holds
            more than one statement, does not begin with ``SELECT``/``WITH``, or
            names a write/DDL keyword outside quotes.
    """
    scanned = _scan(sql)
    cleaned = scanned.sql.rstrip(";").strip()
    shadow = scanned.shadow.rstrip(";").strip()
    if not cleaned:
        raise UnsafeQueryError("empty query")
    if ";" in shadow:
        raise UnsafeQueryError("multiple statements are not allowed")
    head = shadow.lstrip("(").lower()
    if not (head.startswith("select") or head.startswith("with")):
        raise UnsafeQueryError("only SELECT/WITH queries are allowed")
    # SQLite would reject an unclosed quote too, but its tail may be hiding a
    # `;` from the check above, so it is refused here rather than passed on. It
    # comes after the SELECT/WITH check because a reply that is prose, not SQL,
    # often has a stray apostrophe or backtick, and "this is not a query" is the
    # more useful thing to tell the user — and the repair prompt.
    if scanned.unclosed is not None:
        kind = "string literal" if scanned.unclosed == "'" else "quoted identifier"
        raise UnsafeQueryError(f"unterminated {kind}")
    if _FORBIDDEN.search(shadow):
        raise UnsafeQueryError("query contains a forbidden keyword")
    return cleaned


def run(
    db_path: str,
    sql: str,
    *,
    max_rows: int = 1000,
    timeout_ms: int | None = DEFAULT_TIMEOUT_MS,
) -> QueryResult:
    """Execute validated SQL against a read-only connection.

    At most ``max_rows`` rows are returned. One row beyond the cap is fetched
    purely as a probe: the cursor gives no "there is more" signal, so fetching
    exactly ``max_rows`` cannot distinguish a result that happens to be that
    long from one that was cut short. The extra row is discarded and only its
    existence is reported, via ``QueryResult.truncated``.

    The query is cancelled with :class:`QueryTimeoutError` if it is still
    running ``timeout_ms`` milliseconds after execution begins. The deadline
    covers fetching as well as compiling and executing, because a query can be
    cheap to start and expensive to drain — a row cap bounds how much comes
    back, not how much work SQLite does to produce it. Pass ``timeout_ms=None``
    to run with no deadline.
    """
    # Checked before the SQL is even looked at: a bad ``timeout_ms`` is the
    # caller's own mistake, and reporting it as such is clearer than letting it
    # surface later as a query that never times out.
    if timeout_ms is not None and timeout_ms <= 0:
        raise ValueError(
            "timeout_ms must be a positive number of milliseconds, "
            "or None to run without a deadline"
        )

    cleaned = validate(sql)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.set_authorizer(_authorizer)
    expired = [False] if timeout_ms is None else _install_deadline(conn, timeout_ms)
    try:
        try:
            cur = conn.execute(cleaned)
            columns = [d[0] for d in cur.description] if cur.description else []
            fetched = cur.fetchmany(max_rows + 1)
        except sqlite3.DatabaseError as exc:
            # Tested first: an abort raises an ordinary OperationalError, so
            # without the flag it would fall through to the clauses below and
            # be reported as an unexplained engine error.
            if expired[0]:
                raise QueryTimeoutError(
                    f"query cancelled after exceeding its {timeout_ms} ms "
                    "execution deadline"
                ) from exc
            # The authorizer reports a denial as a generic "not authorized"
            # DatabaseError. Re-raise it as UnsafeQueryError so callers see one
            # exception type for "this SQL was refused", whichever layer
            # refused it; any other DatabaseError (bad table name, SQL syntax
            # error) propagates unchanged.
            if "not authorized" in str(exc):
                raise UnsafeQueryError(
                    f"query denied by the engine-level authorizer: {exc}"
                ) from exc
            raise
        return QueryResult(
            columns=columns,
            rows=fetched[:max_rows],
            truncated=len(fetched) > max_rows,
        )
    finally:
        conn.close()
