"""The product-share-of-category rule: routing, guards and its numbers."""

from __future__ import annotations

import os
import sqlite3
from typing import Any

import pytest

from nl2sql import generator
from nl2sql.llm import NoRuleMatchError, OfflineBackend

DB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "store.db")

#: A fragment unique to this rule's SQL, used to tell which rule answered.
_MARKER = "AS pct_of_category"

#: A fragment unique to the category-share rule, the neighbour this rule splits from.
_CATEGORY_SHARE_MARKER = "AS pct_of_total"


def _sql(question: str) -> str:
    return OfflineBackend().to_sql(question, schema="")


@pytest.mark.parametrize(
    "question",
    [
        "What share of its category's revenue does each product account for?",
        "Show each product's share of category revenue.",
        "What percentage of each category's revenue comes from each product?",
        "What proportion of category revenue does each product bring in?",
        "Break down each category's revenue by product share.",
    ],
)
def test_product_level_share_questions_reach_the_rule(question: str) -> None:
    assert _MARKER in _sql(question)


@pytest.mark.parametrize(
    "question",
    [
        # Picks one product rather than listing every product's share.
        "Which product has the largest share of its category?",
        # A different denominator: units, not revenue.
        "What share of units in each category does each product account for?",
        # A year the SQL does not filter on.
        "What share of category revenue did each product make in 2024?",
    ],
)
def test_questions_it_cannot_answer_do_not_reach_it(question: str) -> None:
    try:
        sql = _sql(question)
    except NoRuleMatchError:
        return
    assert _MARKER not in sql


@pytest.mark.parametrize(
    "question",
    [
        "What percentage of revenue comes from each category?",
        # "Product category" names a category, not a product.
        "What percentage of revenue comes from each product category?",
    ],
)
def test_category_level_share_still_reaches_the_category_rule(question: str) -> None:
    """Splitting off products must not take the category-share questions with it."""
    sql = _sql(question)
    assert _CATEGORY_SHARE_MARKER in sql
    assert _MARKER not in sql


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_result_matches_an_independent_python_aggregation() -> None:
    """Recompute each product's revenue and its category total in Python.

    Ordering follows the rule's ORDER BY (category, then share descending,
    then product name), so the comparison is exact, row for row.
    """
    conn = sqlite3.connect(DB)
    products = {
        pid: (category, name)
        for pid, category, name in conn.execute("SELECT id, category, name FROM products")
    }
    revenue = {pid: 0.0 for pid in products}
    for pid, qty, price in conn.execute(
        "SELECT product_id, quantity, unit_price FROM order_items"
    ):
        revenue[pid] += qty * price
    conn.close()

    category_total: dict[str, float] = {}
    for pid, (category, _) in products.items():
        category_total[category] = category_total.get(category, 0.0) + revenue[pid]

    expected: list[tuple[Any, ...]] = [
        (
            category,
            name,
            round(revenue[pid], 2),
            round(100.0 * revenue[pid] / category_total[category], 2),
        )
        for pid, (category, name) in products.items()
    ]
    expected.sort(key=lambda row: (row[0], -row[3], row[1]))

    ans = generator.answer_question(
        DB, "What share of its category's revenue does each product account for?"
    )
    assert ans.result.columns == ["category", "product", "revenue", "pct_of_category"]
    assert [tuple(r) for r in ans.result.rows] == expected


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_shares_sum_to_100_within_each_category() -> None:
    """The window is partitioned by category, not taken over the whole result.

    An ``OVER ()`` window would make the shares sum to 100 across all twelve
    products instead, so each category on its own would sum to far less.
    """
    ans = generator.answer_question(
        DB, "What share of its category's revenue does each product account for?"
    )
    sums: dict[str, float] = {}
    for category, _, _, pct in ans.result.rows:
        sums[category] = sums.get(category, 0.0) + pct
    assert len(sums) == 4
    for category, total in sums.items():
        # Each share is rounded to 2 dp, so a category's sum can drift by a
        # few hundredths from exactly 100.
        assert total == pytest.approx(100.0, abs=0.05), category
