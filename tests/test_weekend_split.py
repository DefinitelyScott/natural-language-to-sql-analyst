"""The weekend-vs-weekday rule: routing, guards, and the two-row split.

Before this rule, weekend phrasings were not declined but answered wrongly:
"orders on weekends vs weekdays" reached the bare order count, "revenue on
weekends vs weekdays" the seven-row day-of-week rule, "average order value on
weekends" the all-orders figure. These tests pin three things: the weekend
wordings reach the rule, the phrasings it must not answer decline (or still
reach the rule that owns them), and the SQL's classification and totals agree
with an independent Python tally over the sample database.
"""

from __future__ import annotations

import datetime as dt
import os
import sqlite3

import pytest

from nl2sql.llm import OfflineBackend

DB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "store.db")

#: Fragment unique to the weekend rule's SQL, used to tell which rule answered.
_WEEKEND = "AS day_type"


def _matches(question: str) -> list[int]:
    return OfflineBackend().matching_rule_indexes(question)


def _answers_weekend(question: str) -> bool:
    backend = OfflineBackend()
    indexes = backend.matching_rule_indexes(question)
    return bool(indexes) and _WEEKEND in backend.to_sql(question, schema="")


@pytest.mark.parametrize(
    "question",
    [
        "How do weekends compare with weekdays for orders and revenue?",
        "How many orders were placed on weekends vs weekdays?",
        "Show revenue on weekends vs weekdays.",
        "Compare weekend and weekday revenue.",
        "Do we sell more on weekends or weekdays?",
        "Weekend vs weekday sales",
        "How much revenue comes from weekend orders?",
        "What share of orders happen on the weekend?",
        # Previously answered by the plain AOV rule with the all-orders figure.
        "What is the average order value on weekends vs weekdays?",
    ],
)
def test_weekend_phrasings_reach_the_rule(question: str) -> None:
    assert _answers_weekend(question)


@pytest.mark.parametrize(
    "question",
    [
        # Period-scoped: the SQL covers every weekend on record. "This
        # weekend" and "last weekend" are declined by the shared period
        # guard, which now lists "weekend" as a unit; before that they fell
        # through to the unscoped order count.
        "How many orders did we get this weekend?",
        "What was revenue last weekend?",
        "Show weekend revenue in 2024.",
        # Picks one weekend rather than asking for the split.
        "Which weekend had the most orders?",
        "What was our busiest weekend?",
        # A second dimension: the split SQL has no GROUP BY month.
        "Show weekend revenue by month.",
        # No sales or order word: "weekend" alone is not a question about orders.
        "What are our weekend opening hours?",
    ],
)
def test_questions_the_weekend_sql_does_not_answer_decline(question: str) -> None:
    assert _matches(question) == []


@pytest.mark.parametrize(
    "question",
    [
        # Owned by other rules; nothing here says "weekend".
        "Show revenue by day of week.",
        "Show weekly revenue.",
        "What is the average order value?",
        "Show the 7-day moving average of daily revenue.",
        "How many orders do we have?",
        # Asks how the split changed, which the two-row totals do not show.
        "Show weekend revenue growth.",
    ],
)
def test_weekend_rule_does_not_answer_other_shapes(question: str) -> None:
    assert not _answers_weekend(question)


def test_weekend_rule_outranks_the_rules_it_used_to_lose_to() -> None:
    # Each of these also matches a broader rule registered later (the order
    # count, the day-of-week series, the plain AOV figure, total revenue).
    # First-match resolution must reach the weekend rule, so it has to be
    # registered ahead of all four.
    backend = OfflineBackend()
    for question in [
        "How many orders were placed on weekends vs weekdays?",
        "Show revenue on weekends vs weekdays.",
        "What is the average order value on weekends vs weekdays?",
        "How much revenue comes from weekend orders?",
    ]:
        indexes = backend.matching_rule_indexes(question)
        assert indexes, question
        assert _WEEKEND in backend.to_sql(question, schema=""), question


def test_sqlite_weekday_digits_agree_with_python() -> None:
    # The rule treats strftime('%w') IN (0, 6) as the weekend. Python's
    # weekday() numbers Monday as 0 and Sunday as 6, so the two conventions
    # differ and the mapping is worth pinning for every day of one week.
    conn = sqlite3.connect(":memory:")
    try:
        for offset in range(7):
            day = dt.date(2024, 1, 1) + dt.timedelta(days=offset)  # 2024-01-01 is a Monday
            (digit,) = conn.execute(
                "SELECT CAST(strftime('%w', ?) AS INTEGER)", (day.isoformat(),)
            ).fetchone()
            is_weekend_sql = digit in (0, 6)
            is_weekend_py = day.weekday() >= 5
            assert is_weekend_sql == is_weekend_py, day
    finally:
        conn.close()


def test_end_to_end_split_matches_a_python_tally() -> None:
    sql = OfflineBackend().to_sql(
        "How do weekends compare with weekdays for orders and revenue?", schema=""
    )
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        rows = conn.execute(sql).fetchall()
        totals: dict[int, float] = {}
        dates: dict[int, str] = {}
        for order_id, order_date, amount in conn.execute(
            "SELECT o.id, o.order_date, oi.quantity * oi.unit_price "
            "FROM orders o JOIN order_items oi ON oi.order_id = o.id"
        ):
            totals[order_id] = totals.get(order_id, 0.0) + amount
            dates[order_id] = order_date
    finally:
        conn.close()

    by_type: dict[str, list[float]] = {"Weekday": [], "Weekend": []}
    for order_id, total in totals.items():
        label = "Weekend" if dt.date.fromisoformat(dates[order_id]).weekday() >= 5 else "Weekday"
        by_type[label].append(total)

    # Exactly two rows, Weekday first (alphabetical), with the orders counted
    # once each rather than once per line item.
    assert [r[0] for r in rows] == ["Weekday", "Weekend"]
    assert {r[0]: r[1] for r in rows} == {k: len(v) for k, v in by_type.items()}
    # Shares sum to the whole population and each matches its own count.
    assert sum(r[2] for r in rows) == pytest.approx(100.0, abs=0.1)
    for label, orders, pct, revenue, aov in rows:
        assert pct == pytest.approx(100.0 * orders / len(totals), abs=0.05)
        assert revenue == pytest.approx(sum(by_type[label]), abs=0.01)
        assert aov == pytest.approx(sum(by_type[label]) / orders, abs=0.01)
