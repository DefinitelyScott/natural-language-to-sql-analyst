"""The repeat-customer-rate rule: routing, guards, and its numbers.

The rule exists because "what percentage of customers are repeat customers?"
used to reach the repeat-*count* rule on the words "repeat customers" and come
back as a bare integer. These tests pin both halves of the fix: share
phrasings reach the rate, and the count rule no longer accepts them.
"""

from __future__ import annotations

import os
import sqlite3

import pytest

from nl2sql import generator
from nl2sql.llm import NoRuleMatchError, OfflineBackend

DB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "store.db")

#: A fragment unique to this rule's SQL, used to tell which rule answered.
_MARKER = "AS repeat_rate_pct"

#: A fragment unique to the repeat-count rule, the neighbour this rule splits from.
_COUNT_MARKER = "HAVING COUNT(*) > 1"


def _sql(question: str) -> str:
    return OfflineBackend().to_sql(question, schema="")


@pytest.mark.parametrize(
    "question",
    [
        "What percentage of customers are repeat customers?",
        "What is the repeat customer rate?",
        "What share of our customers have ordered more than once?",
        "What proportion of buyers are returning customers?",
        "What fraction of customers placed more than one order?",
        "Repeat buyer rate?",
    ],
)
def test_share_phrasings_reach_the_rate(question: str) -> None:
    sql = _sql(question)
    assert _MARKER in sql
    assert _COUNT_MARKER not in sql


@pytest.mark.parametrize(
    "question",
    [
        "How many repeat customers are there?",
        "How many returning customers do we have?",
    ],
)
def test_count_phrasings_still_reach_the_count(question: str) -> None:
    """Splitting off the rate must not take the count's own questions with it."""
    sql = _sql(question)
    assert _COUNT_MARKER in sql
    assert _MARKER not in sql


@pytest.mark.parametrize(
    "question",
    [
        # A breakdown the SQL does not compute.
        "What is the repeat customer rate by region?",
        # A year the SQL does not filter on.
        "What was the repeat customer rate in 2023?",
        # Picks one region rather than reporting the whole-business figure.
        "Which region has the highest repeat customer rate?",
        # A share of revenue, not of customers.
        "What percentage of revenue comes from repeat customers?",
    ],
)
def test_questions_it_cannot_answer_do_not_reach_it(question: str) -> None:
    try:
        sql = _sql(question)
    except NoRuleMatchError:
        return
    assert _MARKER not in sql
    assert _COUNT_MARKER not in sql


def test_share_of_customers_by_category_still_reaches_penetration() -> None:
    """The penetration rule owns "share of customers ... category" phrasings.

    Both rules key on "share of customers"; this one also needs a repeat word,
    which the penetration question does not carry.
    """
    sql = _sql("What share of customers bought from each category?")
    assert "AS penetration_pct" in sql
    assert _MARKER not in sql


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_result_matches_an_independent_python_count() -> None:
    """Recount repeat customers and buyers from the raw orders table in Python."""
    conn = sqlite3.connect(DB)
    orders_per_customer: dict[int, int] = {}
    for (customer_id,) in conn.execute("SELECT customer_id FROM orders"):
        orders_per_customer[customer_id] = orders_per_customer.get(customer_id, 0) + 1
    conn.close()

    buyers = len(orders_per_customer)
    repeat = sum(1 for count in orders_per_customer.values() if count > 1)

    ans = generator.answer_question(DB, "What percentage of customers are repeat customers?")
    assert ans.result.columns == ["repeat_customers", "buyers", "repeat_rate_pct"]
    assert [tuple(r) for r in ans.result.rows] == [
        (repeat, buyers, round(100.0 * repeat / buyers, 1))
    ]


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_denominator_is_buyers_not_the_customer_table() -> None:
    """Customers who never ordered are excluded from the base.

    The sample data has signed-up customers with no orders. Dividing by the
    customer table would lower the rate for a reason unrelated to repeat
    behavior, so the rule divides by customers who have ordered at least once
    and reports that base as ``buyers``.
    """
    conn = sqlite3.connect(DB)
    (all_customers,) = conn.execute("SELECT COUNT(*) FROM customers").fetchone()
    (buyers,) = conn.execute("SELECT COUNT(DISTINCT customer_id) FROM orders").fetchone()
    conn.close()
    assert buyers < all_customers, "the sample DB no longer has never-ordered customers"

    ans = generator.answer_question(DB, "What percentage of customers are repeat customers?")
    (row,) = ans.result.rows
    assert row[1] == buyers
    assert row[1] != all_customers
