"""The "no orders" phrasings of the never-ordered rule, and the guards they need.

"Show customers with no orders." used to decline because the never-ordered rule
required the literal word "never". The phrasing is ambiguous in a way "never"
is not: with a window attached ("no orders in the last 90 days") it means
lapsed customers, a different population. These tests pin both sides: the
unqualified wordings reach the never-ordered rule, and every time-qualified or
grouped wording does not.
"""

from __future__ import annotations

import os
import sqlite3

import pytest

from nl2sql.llm import NoRuleMatchError, OfflineBackend

DB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "store.db")

#: Fragments unique to each rule's SQL, used to tell which rule answered.
_NEVER_ORDERED = "WHERE NOT EXISTS"
_AT_RISK = "customer_last_order"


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
        "Show customers with no orders.",
        "List the customers without any orders.",
        "Which customers have zero orders?",
        "Which customers have placed no orders?",
        "Show me customers without an order.",
    ],
)
def test_unqualified_no_orders_wordings_reach_the_never_ordered_rule(
    question: str,
) -> None:
    assert _NEVER_ORDERED in _sql(question)


def test_a_named_relative_window_still_reaches_the_at_risk_rule() -> None:
    # The guard must hand this reading on, not swallow it: "no orders in the
    # last 90 days" is the at-risk rule's question, and it was answered
    # before this change.
    sql = _sql("Which customers have no orders in the last 90 days?")
    assert _AT_RISK in sql
    assert _NEVER_ORDERED not in sql


@pytest.mark.parametrize(
    "question",
    [
        # A calendar year the SQL does not filter on.
        "Show customers with no orders in 2024.",
        # A window bounded by a connective rather than a named period.
        "Which customers have had no orders since March?",
        "Which customers have no orders within the last quarter?",
        "Show customers with no orders recently.",
        # A breakdown the SQL does not compute.
        "Show customers with no orders in each region.",
    ],
)
def test_qualified_wordings_do_not_reach_the_never_ordered_rule(question: str) -> None:
    sql = _sql_or_none(question)
    assert sql is None or _NEVER_ORDERED not in sql


def test_products_with_no_orders_is_not_answered_with_customers() -> None:
    # The alternative is anchored on "customers"; an unsold-products question
    # has no rule and must decline rather than list customers.
    assert _sql_or_none("Which products have no orders?") is None


def test_the_never_and_no_orders_wordings_return_the_same_rows() -> None:
    # Routing to the same rule is the claim; returning identical rows on the
    # real sample data is the evidence that the claim means what it says.
    if not os.path.exists(DB):
        pytest.skip("sample DB not built; run scripts/build_sample_db.py")
    with sqlite3.connect(DB) as conn:
        never = conn.execute(_sql("Which customers have never placed an order?")).fetchall()
        no_orders = conn.execute(_sql("Show customers with no orders.")).fetchall()
    assert never == no_orders
    assert never, "sample data is expected to contain customers who never ordered"
