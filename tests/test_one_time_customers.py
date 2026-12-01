"""The one-time-customers rule, and the customer-count guard that came with it.

Before this rule existed, "how many customers bought only once?" fell through
to the plain customer count and was answered with 120, the size of the whole
``customers`` table. These tests pin the fix from both sides: the one-time
wordings reach the new rule, and questions about a *subset* of customers no
longer reach the whole-table count.
"""

from __future__ import annotations

import os
import sqlite3
from collections import Counter

import pytest

from nl2sql import generator
from nl2sql.llm import NoRuleMatchError, OfflineBackend

DB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "store.db")

#: Fragments unique to each rule's SQL, used to tell which rule answered.
_ONE_TIME = "AS one_time_customers"
_CUSTOMER_COUNT = "AS customer_count"


def _sql(question: str) -> str:
    return OfflineBackend().to_sql(question, schema="")


def _sql_or_none(question: str) -> str | None:
    """The SQL a question routes to, or ``None`` when the backend declines."""
    try:
        return _sql(question)
    except NoRuleMatchError:
        return None


@pytest.mark.parametrize(
    "question",
    [
        "How many customers have placed only one order?",
        "How many one-time customers are there?",
        "How many customers ordered just once?",
        "How many single-purchase customers do we have?",
        "What is the number of one-time buyers?",
        "How many customers placed exactly one order?",
    ],
)
def test_one_time_wordings_reach_the_rule(question: str) -> None:
    assert _ONE_TIME in _sql(question)


@pytest.mark.parametrize(
    "question",
    [
        # Asks for names, but the rule returns a single count.
        "Which customers ordered only once?",
        # A year the SQL does not filter on.
        "How many customers bought only once in 2024?",
        # A grouping the SQL does not compute.
        "How many one-time buyers are in each region?",
    ],
)
def test_questions_it_cannot_answer_do_not_reach_it(question: str) -> None:
    sql = _sql_or_none(question)
    assert sql is None or _ONE_TIME not in sql


@pytest.mark.parametrize(
    "question",
    [
        "How many customers have placed an order?",
        "How many customers bought something?",
        "How many customers have purchased from us?",
        "How many customers spent over $500?",
    ],
)
def test_behaviour_qualified_counts_do_not_fall_through_to_the_table_count(
    question: str,
) -> None:
    """Each of these counts a subset; the whole-table count would over-report."""
    sql = _sql_or_none(question)
    assert sql is None or _CUSTOMER_COUNT not in sql


@pytest.mark.parametrize(
    "question",
    ["How many customers do we have?", "How many customers are there?", "How many users?"],
)
def test_plain_customer_count_still_answers(question: str) -> None:
    assert _CUSTOMER_COUNT in _sql(question)


def test_never_ordered_is_still_answered_by_its_own_rule() -> None:
    """The guard must not break the never-ordered rule registered ahead of it."""
    sql = _sql("How many customers have never ordered?")
    assert "NOT EXISTS" in sql
    assert _CUSTOMER_COUNT not in sql


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_result_matches_an_independent_python_count() -> None:
    """Count orders per customer in Python and keep the customers with exactly one."""
    conn = sqlite3.connect(DB)
    per_customer = Counter(cid for (cid,) in conn.execute("SELECT customer_id FROM orders"))
    conn.close()
    expected = sum(1 for n in per_customer.values() if n == 1)

    ans = generator.answer_question(DB, "How many customers have placed only one order?")
    assert ans.result.columns == ["one_time_customers"]
    assert [tuple(r) for r in ans.result.rows] == [(expected,)]
    # A non-trivial count on the sample data, so a rule that returned 0 fails.
    assert expected > 0


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_one_time_and_repeat_partition_the_customers_who_ordered() -> None:
    """One-time + repeat = customers with at least one order (not all customers).

    The sample data includes customers who never ordered, so this also checks
    that neither count is secretly "total customers minus the other one".
    """
    one_time = generator.answer_question(DB, "How many one-time customers are there?")
    repeat = generator.answer_question(DB, "How many repeat customers are there?")
    conn = sqlite3.connect(DB)
    (ordering,) = conn.execute("SELECT COUNT(DISTINCT customer_id) FROM orders").fetchone()
    (total,) = conn.execute("SELECT COUNT(*) FROM customers").fetchone()
    conn.close()

    assert one_time.result.rows[0][0] + repeat.result.rows[0][0] == ordering
    assert ordering < total
