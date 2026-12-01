"""Render query results in human- and machine-readable formats.

Four formatters share a ``(columns, rows)`` signature so the CLI can select one
by name:

* ``format_table`` — an aligned text table for humans. Supports an optional row
  ``limit`` so the terminal preview stays readable on large result sets.
* ``format_csv`` — RFC-4180 CSV via the stdlib ``csv`` writer (handles quoting
  of values that contain commas, quotes, or newlines).
* ``format_json`` — a JSON array of row objects keyed by column name.
* ``format_markdown`` — a GitHub-flavored Markdown pipe table, for pasting an
  answer into a pull request, an issue, a notebook or a written report.

``format_csv``, ``format_json`` and ``format_markdown`` apply no limit of their
own: an export should contain every row it is handed. They cannot promise a
*complete* export, though — ``runner.run`` caps how many rows reach them
(``--max-rows``), and the CLI warns when that cap actually bit.

Keeping these as pure functions (no I/O, no globals) makes them trivial to unit
test and to reuse outside the CLI.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from typing import Any

Row = Sequence[Any]


def format_table(
    columns: Sequence[str],
    rows: Sequence[Row],
    *,
    limit: int | None = None,
) -> str:
    """Render results as a column-aligned text table.

    When ``limit`` is given and there are more rows than that, only the first
    ``limit`` rows are shown followed by a "... (N more rows)" line. ``None``
    values render as empty cells.
    """
    if not columns:
        return "(no columns)"

    shown = list(rows) if limit is None else list(rows)[:limit]
    str_rows = [["" if v is None else str(v) for v in row] for row in shown]

    widths = [len(c) for c in columns]
    for row in str_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    lines = ["  ".join(c.ljust(widths[i]) for i, c in enumerate(columns))]
    lines.extend(
        "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))
        for row in str_rows
    )
    if limit is not None and len(rows) > limit:
        lines.append(f"... ({len(rows) - limit} more rows)")
    return "\n".join(lines)


def format_csv(columns: Sequence[str], rows: Sequence[Row]) -> str:
    """Render results as CSV with a header row. Writes every row given."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(columns)
    writer.writerows(rows)
    return buffer.getvalue().rstrip("\r\n")


def format_json(columns: Sequence[str], rows: Sequence[Row]) -> str:
    """Render results as a JSON array of row objects. Writes every row given.

    ``default=str`` keeps the call from failing on any value type SQLite can
    return that is not natively JSON-serializable (e.g. ``bytes``).

    ``strict=True`` turns a column/row length mismatch into an error instead of
    silently dropping the extra cells — a truncated record that still looks
    well-formed is the worst possible export.
    """
    records = [dict(zip(columns, row, strict=True)) for row in rows]
    return json.dumps(records, indent=2, default=str)


def _is_numeric(value: Any) -> bool:
    """True for ints and floats, excluding ``bool`` (a subclass of ``int``)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _markdown_cell(value: Any) -> str:
    """Render one value so it cannot break the table it sits in.

    A ``|`` would end the cell early and a newline would end the row, so the
    first is escaped and the second collapsed to a space. Backslashes are
    escaped *first*: otherwise a value's trailing backslash would combine
    with the escape added for a following pipe and cancel it. ``None`` is an empty
    cell, as in the text table.
    """
    if value is None:
        return ""
    text = str(value).replace("\\", "\\\\").replace("|", "\\|")
    return " ".join(text.splitlines())


def format_markdown(columns: Sequence[str], rows: Sequence[Row]) -> str:
    """Render results as a GitHub-flavored Markdown table. Writes every row given.

    A column is right-aligned (``---:``) when every non-empty value in it is a
    number, so figures line up by magnitude when rendered; anything else is
    left-aligned. The alignment is decided from the data rather than the column
    name, because a name such as ``order_count`` is a convention, not a type.

    This is a *presentation* format, not a lossless export: a newline inside a
    value becomes a space. Use ``format_csv`` or ``format_json`` when the output
    will be read back by a program.

    As in ``format_json``, a row whose length differs from ``columns`` raises
    ``ValueError`` rather than producing a table with a silently missing cell.
    """
    if not columns:
        return "(no columns)"
    for number, row in enumerate(rows, start=1):
        if len(row) != len(columns):
            raise ValueError(
                f"row {number} has {len(row)} values for {len(columns)} columns"
            )

    def right_aligned(index: int) -> bool:
        values = [row[index] for row in rows if row[index] is not None]
        return bool(values) and all(_is_numeric(v) for v in values)

    header = "| " + " | ".join(_markdown_cell(c) for c in columns) + " |"
    rule = "| " + " | ".join(
        "---:" if right_aligned(i) else "---" for i in range(len(columns))
    ) + " |"
    body = [
        "| " + " | ".join(_markdown_cell(v) for v in row) + " |" for row in rows
    ]
    return "\n".join([header, rule, *body])
