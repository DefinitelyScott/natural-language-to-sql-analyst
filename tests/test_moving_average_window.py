"""The moving-average rule must answer only the window its SQL computes.

The rule's SQL is fixed at a 7-day frame over daily revenue for every date on
record. Its matcher used to accept any "moving average", so "the 30-day moving
average" and "a 3-month rolling average" came back as the 7-day series: a
plausible smoothed line answering a different question. ``_WEEK_WINDOW_ONLY``
makes the rule decline any other window length, a coarser series, or a period
scope. These tests pin both sides: the questions that must still reach the rule
and the ones that must now decline.
"""

from __future__ import annotations

import re

import pytest

from nl2sql.llm import NoRuleMatchError, OfflineBackend
from nl2sql.rules import _OTHER_WINDOW, _WEEK_WINDOW_ONLY

#: The frame clause that identifies the moving-average rule's SQL.
SEVEN_DAY_FRAME = "ROWS BETWEEN 6 PRECEDING AND CURRENT ROW"


def _sql(question: str) -> str:
    return OfflineBackend().to_sql(question, schema="")


@pytest.mark.parametrize(
    "question",
    [
        "Show the 7-day moving average of daily revenue.",
        "Show the seven day moving average of revenue.",
        "What is the 1-week rolling average of sales?",
        # "Weekly" between the qualifier and "average" names the window itself.
        "Smooth daily revenue with a rolling weekly average.",
        "Show the rolling 7-day average of revenue.",
        # No window named: the 7-day default, visible in the avg_7day column.
        "What is the rolling average of daily sales?",
        # "per day" must not be read as a window length.
        "Show the moving average of revenue per day.",
    ],
)
def test_one_week_windows_reach_the_rule(question: str) -> None:
    assert SEVEN_DAY_FRAME in _sql(question)


@pytest.mark.parametrize(
    "question",
    [
        "Show the 30-day moving average of daily revenue.",
        "Show a 3-month rolling average of revenue.",
        "What is the fourteen-day moving average of sales?",
        # Contains "7-day" as a substring but is a 17-day window.
        "Show the 17-day moving average of revenue.",
        "Show the monthly moving average of revenue.",
        "Show the rolling average of weekly revenue.",
        "Show the 7-day moving average of daily revenue in 2023.",
        "Show the moving average of daily revenue for the last 90 days.",
    ],
)
def test_other_windows_series_and_periods_decline(question: str) -> None:
    with pytest.raises(NoRuleMatchError):
        _sql(question)


@pytest.mark.parametrize(
    ("text", "is_other"),
    [
        ("7-day", False),
        ("seven days", False),
        ("one week", False),
        ("1-week", False),
        ("30-day", True),
        ("17-day", True),
        ("two weeks", True),
        ("3-month", True),
        ("quarterly", True),
        ("weekly revenue", True),
        ("weekly average", False),
        ("per day", False),
        ("daily", False),
    ],
)
def test_other_window_vocabulary(text: str, is_other: bool) -> None:
    """Unit-level check of the window classifier, independent of the catalog."""
    assert bool(re.search(_OTHER_WINDOW, text, re.I)) is is_other


def test_guard_is_anchored() -> None:
    """The prefix must anchor at the start, like the other guards in the family.

    Unanchored, the lookaheads would be re-tried at every position and a
    window named early in the question could be skipped past.
    """
    assert _WEEK_WINDOW_ONLY.startswith(r"\A")
