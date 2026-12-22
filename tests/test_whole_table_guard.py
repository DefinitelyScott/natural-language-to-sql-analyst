"""One-figure rules must decline a question that asks which *group* wins.

A rule such as average order value returns a single number for the whole
table. ``_UNGROUPED_ONLY`` already stops it answering a breakdown spelled with
a preposition ("average order value by category"), but a question can ask for
a per-group comparison without one, by naming the grouping as its subject:
"which region has the highest average order value?". That used to match on the
words "average order value" and come back as the all-orders figure, which does
not name a region at all. ``_WHOLE_TABLE_ONLY`` declines those.

These tests pin three things: the misrouted questions now decline, the
questions the guarded rules exist for still reach them, and the guard is only
ever attached to a rule that really does return one row.
"""

from __future__ import annotations

import os
import re
import sqlite3

import pytest

from nl2sql.llm import NoRuleMatchError, OfflineBackend
from nl2sql.rules import _PICKS_A_GROUP, _WHOLE_TABLE_ONLY, build_catalog

DB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "store.db")

#: How many rules carry the guard. Pinned so that removing it from a rule (or
#: adding it to a new one) is a deliberate, reviewed edit to this file.
GUARDED_RULE_COUNT = 11


def _sql(question: str) -> str:
    return OfflineBackend().to_sql(question, schema="")


def _guarded_rules() -> list[tuple[re.Pattern[str], str]]:
    """Every catalog rule whose matcher carries ``_WHOLE_TABLE_ONLY``."""
    return [(p, sql) for p, sql in build_catalog() if _WHOLE_TABLE_ONLY in p.pattern]


@pytest.mark.parametrize(
    "question",
    [
        # Average order value: each used to return the all-orders average.
        "Which customer has the highest average order value?",
        "Which category has the highest average order value?",
        "What region has the highest average order value?",
        "Which of our regions has the lowest average order value?",
        # Median order value and items per order.
        "Which region has the highest median order value?",
        "Which customer has the most items per order?",
        # The whole-table totals.
        "Which quarter had the highest total sales?",
        "Which category has the highest number of orders?",
        "Which category has the highest product count?",
        # The whole-table averages and the repeat-customer count.
        "Which category has the highest revenue per customer?",
        "Which region has the longest customer lifespan?",
        "Which customer has the shortest time between orders?",
        "Which region has the most repeat customers?",
    ],
)
def test_which_group_questions_decline(question: str) -> None:
    with pytest.raises(NoRuleMatchError):
        _sql(question)


@pytest.mark.parametrize(
    "question",
    [
        # The three order-level statistics now carry _UNGROUPED_ONLY too.
        "What is the average order value by category?",
        "What is the median order value by region?",
        "What is the average number of items per order by category?",
    ],
)
def test_breakdowns_the_order_statistics_cannot_compute_decline(question: str) -> None:
    with pytest.raises(NoRuleMatchError):
        _sql(question)


@pytest.mark.parametrize(
    ("question", "sql_fragment"),
    [
        ("What is the average order value?", "AS average_order_value"),
        ("What is the median order value?", "median"),
        ("What is the average number of items per order?", "per_order"),
        ("What is the average revenue per customer?", "per_customer"),
        ("What is the average customer lifespan?", "lifespan"),
        ("How many repeat customers are there?", "AS repeat_customers"),
        ("What is the average time between orders?", "gap_days"),
        ("What is the total revenue?", "AS total_revenue"),
        ("How many orders do we have?", "AS order_count"),
        ("How many products are in the catalog?", "AS product_count"),
        # "What" followed by something other than a grouping is not a
        # which-group question and must not be declined.
        ("What total revenue have we made?", "AS total_revenue"),
        ("What's our average order value?", "AS average_order_value"),
    ],
)
def test_whole_table_questions_still_reach_their_rule(question: str, sql_fragment: str) -> None:
    assert sql_fragment in _sql(question)


@pytest.mark.parametrize(
    ("question", "sql_fragment"),
    [
        # Comparisons the catalog implements are matched by earlier rules and
        # are not affected by the guard on the fall-through rule.
        ("Which region has the most customers?", "GROUP BY"),
        ("Which month had the highest revenue?", "ORDER BY"),
        ("What is the average order value by region?", "GROUP BY c.region"),
        ("What is the average order value by month in 2024?", "GROUP BY"),
        # List rules: "which customers" is the question they answer.
        ("Which customers placed the most orders?", "GROUP BY"),
        ("Which customers have never placed an order?", "customers"),
    ],
)
def test_implemented_comparisons_and_list_rules_are_untouched(
    question: str, sql_fragment: str
) -> None:
    assert sql_fragment in _sql(question)


def test_guard_body_recognises_subject_groupings_only() -> None:
    body = re.compile(_PICKS_A_GROUP, re.I)
    assert body.search("Which region has the highest average order value?")
    assert body.search("In what month were total sales highest?")
    assert body.search("Which of the categories has the most orders?")
    # A grouping named after a preposition is _GROUPED's job, not this one's.
    assert not body.search("What is the average order value by region?")
    # "what"/"which" followed by anything but a grouping is left alone.
    assert not body.search("What is the total revenue?")
    assert not body.search("Which is larger, total revenue or total sales?")


def test_guard_is_attached_to_the_expected_number_of_rules() -> None:
    assert len(_guarded_rules()) == GUARDED_RULE_COUNT


def test_every_guarded_rule_returns_exactly_one_row() -> None:
    # The guard is only sound on a rule that returns a single figure: a list
    # rule ("which customers placed the most orders?") legitimately answers a
    # which-group question. Running each guarded rule's SQL catches the guard
    # being copied onto a rule of the wrong shape.
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        for pattern, sql in _guarded_rules():
            rows = conn.execute(sql).fetchall()
            assert len(rows) == 1, pattern.pattern
    finally:
        conn.close()
