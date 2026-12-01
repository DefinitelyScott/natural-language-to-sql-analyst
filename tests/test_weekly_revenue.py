"""The weekly-revenue rule: routing, guards, and the Monday week label.

Before this rule, every weekly phrasing ("revenue by week", "weekly sales")
fell through to a miss. These tests pin three things: the weekly wordings
reach the rule, the phrasings it must not answer still decline (or still reach
the rule that owns them), and the SQL's week label and totals agree with an
independent Python tally over the sample database.
"""

from __future__ import annotations

import datetime as dt
import os
import sqlite3

import pytest

from nl2sql.llm import OfflineBackend

DB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "store.db")

#: Fragment unique to the weekly rule's SQL, used to tell which rule answered.
_WEEKLY = "AS week_start"


def _matches(question: str) -> list[int]:
    return OfflineBackend().matching_rule_indexes(question)


def _answers_weekly(question: str) -> bool:
    backend = OfflineBackend()
    indexes = backend.matching_rule_indexes(question)
    return bool(indexes) and _WEEKLY in backend.to_sql(question, schema="")


@pytest.mark.parametrize(
    "question",
    [
        "Show weekly revenue.",
        "What was revenue by week?",
        "What were total sales each week?",
        "Show week-by-week revenue.",
        "Show weekly orders.",
        "Revenue per week",
    ],
)
def test_weekly_phrasings_reach_the_rule(question: str) -> None:
    assert _answers_weekly(question)


@pytest.mark.parametrize(
    "question",
    [
        # Period-scoped: the SQL covers every week on record.
        "Show weekly revenue in 2024.",
        "Show revenue by week for the last 3 months.",
        # Summaries or rankings of the series, not the series itself.
        "What is the average weekly revenue?",
        "Which week had the highest revenue?",
        "Show the rolling average of weekly revenue.",
    ],
)
def test_questions_the_weekly_sql_does_not_answer_decline(question: str) -> None:
    assert _matches(question) == []


@pytest.mark.parametrize(
    "question",
    [
        # A second dimension: the weekly SQL has no GROUP BY region/category.
        "Show weekly revenue by region.",
        "Show weekly sales per category.",
        # Owned by other rules; "week" alone must not pull them here.
        "Show revenue by day of week.",
        "Show the 7-day moving average of daily revenue.",
        "How many orders were placed each month?",
    ],
)
def test_weekly_rule_does_not_answer_other_shapes(question: str) -> None:
    assert not _answers_weekly(question)


def _monday_of(day: str) -> str:
    """Return the ISO date of the Monday that starts ``day``'s week."""
    d = dt.date.fromisoformat(day)
    return (d - dt.timedelta(days=d.weekday())).isoformat()


def test_week_label_is_the_monday_on_or_before_each_date() -> None:
    # The SQLite idiom date(d, '-6 days', 'weekday 1') must agree with
    # Python's weekday arithmetic for every day of the week, including a
    # Monday (maps to itself) and a Sunday (maps six days back), and across
    # a year boundary, which is the case strftime('%W') gets wrong.
    days = [
        "2024-01-01",  # Monday
        "2024-01-07",  # Sunday
        "2024-02-29",  # leap day, Thursday
        "2024-12-31",  # Tuesday; its week started 2024-12-30
        "2025-01-05",  # Sunday; same week as 2024-12-31
    ]
    conn = sqlite3.connect(":memory:")
    try:
        for day in days:
            (label,) = conn.execute("SELECT date(?, '-6 days', 'weekday 1')", (day,)).fetchone()
            assert label == _monday_of(day), day
    finally:
        conn.close()


def test_end_to_end_weekly_revenue_matches_a_python_tally() -> None:
    sql = OfflineBackend().to_sql("Show weekly revenue.", schema="")
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        rows = conn.execute(sql).fetchall()
        orders: dict[str, set[int]] = {}
        revenue: dict[str, float] = {}
        for order_id, order_date, amount in conn.execute(
            "SELECT o.id, o.order_date, oi.quantity * oi.unit_price "
            "FROM orders o JOIN order_items oi ON oi.order_id = o.id"
        ):
            week = _monday_of(order_date)
            orders.setdefault(week, set()).add(order_id)
            revenue[week] = revenue.get(week, 0.0) + amount
    finally:
        conn.close()

    # One row per week that has orders, in calendar order.
    assert [r[0] for r in rows] == sorted(orders)
    # Orders are counted once each, not once per line item.
    assert {r[0]: r[1] for r in rows} == {w: len(ids) for w, ids in orders.items()}
    for week, _, total in rows:
        assert total == pytest.approx(revenue[week], abs=0.01)
    # Every label is a Monday.
    assert all(dt.date.fromisoformat(r[0]).weekday() == 0 for r in rows)
