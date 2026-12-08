"""A question that names one region or category must be declined.

No rule in the offline catalog filters on a value: every SQL string aggregates
over all four regions and all four categories. A question such as "what is the
total revenue in the West?" therefore has no rule that can answer it, but it
used to match the total-revenue rule on the words "total revenue" and come back
as the all-store figure. ``nl2sql.rules.named_value`` recognises those
questions, and ``OfflineBackend.matching_rule_indexes`` declines them.

These tests pin four things: the value list agrees with the sample database,
the blanket decline is still justified (no rule filters on a value), every
gold question declines once a value is added to it, and ordinary questions
that merely contain a similar word are left alone.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from nl2sql.llm import NoRuleMatchError, OfflineBackend
from nl2sql.rules import DIMENSION_VALUES, build_catalog, named_value

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "store.db"
GOLD = ROOT / "evals" / "gold.jsonl"
PARAPHRASES = ROOT / "evals" / "paraphrases.jsonl"

#: Where each guarded column lives in the sample schema.
_COLUMN_TABLE = {"region": "customers", "category": "products"}

#: One suffix per column, appended to every gold question below.
VALUE_SUFFIXES = (" in the West region", " for the Electronics category")


def _questions(path: Path) -> list[str]:
    """Every question string in a JSONL eval file, whatever key holds it."""
    questions: list[str] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        for key in ("question", "canonical", "paraphrase"):
            if key in record:
                questions.append(record[key])
    return questions


def test_dimension_values_match_the_sample_database() -> None:
    """The hand-kept value list is exactly what the database holds."""
    conn = sqlite3.connect(DB)
    try:
        for column, table in _COLUMN_TABLE.items():
            rows = conn.execute(f"SELECT DISTINCT {column} FROM {table}").fetchall()
            assert {value for (value,) in rows} == set(DIMENSION_VALUES[column])
    finally:
        conn.close()
    assert set(DIMENSION_VALUES) == set(_COLUMN_TABLE)


def test_no_rule_filters_on_a_named_value() -> None:
    """The reason the decline can be catalog-wide.

    If a rule ever compares a column to one of these values, a question naming
    that value becomes answerable, and the blanket check in
    ``matching_rule_indexes`` would wrongly hide the new rule. This test is the
    tripwire for that change.
    """
    literals = [f"'{value}'" for values in DIMENSION_VALUES.values() for value in values]
    for pattern, sql in build_catalog():
        for literal in literals:
            assert literal not in sql, pattern.pattern


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is the total revenue in the West?", ("region", "West")),
        ("how many customers are in the north region?", ("region", "North")),
        ("Show orders for the southern region", ("region", "South")),
        ("What is the best selling product in Electronics?", ("category", "Electronics")),
        ("average order value for fitness products", ("category", "Fitness")),
    ],
)
def test_named_value_reports_the_column_and_stored_spelling(
    question: str, expected: tuple[str, str]
) -> None:
    assert named_value(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        # "lowest" contains "west" and "at least" contains "east".
        "Which month had the lowest revenue?",
        "Which customers placed at least 5 orders?",
        # Naming the column is not naming a value.
        "Show revenue by region",
        "How many products are in each category?",
        # Compass compounds are not one of the four stored regions.
        "What is the total revenue in the Northwest?",
    ],
)
def test_similar_words_are_not_values(question: str) -> None:
    assert named_value(question) is None


def test_no_eval_question_names_a_value() -> None:
    """The guard takes nothing away from the questions the catalog answers."""
    for question in _questions(GOLD) + _questions(PARAPHRASES):
        assert named_value(question) is None, question


@pytest.mark.parametrize("suffix", VALUE_SUFFIXES)
def test_every_gold_question_declines_once_it_names_a_value(suffix: str) -> None:
    """Derived from the gold set, so a new rule is covered without an edit here.

    Runs the whole backend and not one rule's regex: a question the intended
    rule declines must not be picked up by a broader rule further down.
    """
    backend = OfflineBackend()
    for question in _questions(GOLD):
        scoped = question.rstrip("?. ") + suffix + "?"
        assert backend.matching_rule_indexes(scoped) == [], scoped
        with pytest.raises(NoRuleMatchError):
            backend.to_sql(scoped, schema="")


def test_the_error_says_why_the_question_was_declined() -> None:
    with pytest.raises(NoRuleMatchError) as excinfo:
        OfflineBackend().to_sql("What is the total revenue in the West?", schema="")
    message = str(excinfo.value)
    assert "filters on one region" in message
    assert "'West'" in message


def test_other_declines_keep_the_generic_message() -> None:
    with pytest.raises(NoRuleMatchError) as excinfo:
        OfflineBackend().to_sql("What is the meaning of life?", schema="")
    assert str(excinfo.value).startswith("Offline backend has no rule for this question.")
