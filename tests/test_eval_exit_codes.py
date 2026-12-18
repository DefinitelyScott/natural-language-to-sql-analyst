"""Tests for the evaluation harness's exit code, which is what CI actually gates on.

CI runs ``python evals/evaluate.py`` and trusts its exit status. Every printed
metric can be correct and the run still useless as a gate if a failure path
returns 0, so this file drives ``evaluate.main`` through each branch of that
contract with a small, deliberately broken input:

* ``0`` -- every gold question passes and both routing checks hold;
* ``1`` -- any gold question fails, *or* the precision guard trips, *or* a
  paraphrase pair stops routing to its canonical rule;
* ``2`` -- the database is missing (a usage error, reported before any work).

The precision and paraphrase cases matter most. Neither moves the accuracy
number when it breaks -- an over-eager rule or a drifting paraphrase still
returns a well-formed table -- so if they did not gate independently, the run
would exit 0 on exactly the regressions those checks exist to catch.

Each broken input is the real file's format with one bad record, written to a
temporary path and passed through the same ``--precision`` / ``--paraphrases``
flags a user would use, so the test exercises argument handling as well as the
gate rather than calling the check functions directly.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, "evals"))

import evaluate  # noqa: E402

from nl2sql import llm  # noqa: E402

DB = os.path.join(ROOT, "data", "store.db")

# A question the catalog answers (with the total-revenue rule) and a second one
# answered by a different rule. They are used to build a guard that must trip
# and a paraphrase pair that must break. If either assumption ever stops
# holding, ``test_fixture_questions_route_where_assumed`` fails first and says
# so, rather than the gate tests failing for a reason that looks like a bug.
ANSWERED = "What is the total revenue?"
ANSWERED_ELSEWHERE = "How many customers do we have?"


@pytest.fixture
def sample_db() -> str:
    if not os.path.exists(DB):
        pytest.skip("sample DB not built")
    return DB


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> str:
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    return str(path)


def test_fixture_questions_route_where_assumed():
    backend = llm.OfflineBackend()
    answered = backend.matching_rule_indexes(ANSWERED)
    elsewhere = backend.matching_rule_indexes(ANSWERED_ELSEWHERE)
    assert answered, f"no rule answers {ANSWERED!r}"
    assert elsewhere, f"no rule answers {ANSWERED_ELSEWHERE!r}"
    assert answered[0] != elsewhere[0], "both questions route to the same rule"


def test_clean_run_exits_zero(sample_db: str, capsys):
    assert evaluate.main(["--db", sample_db]) == 0
    assert "Failures:" not in capsys.readouterr().out


def test_missing_database_exits_two_before_evaluating(tmp_path, capsys, monkeypatch):
    def _must_not_run(*args, **kwargs):
        raise AssertionError("evaluate() ran although the database is missing")

    monkeypatch.setattr(evaluate, "evaluate", _must_not_run)

    assert evaluate.main(["--db", str(tmp_path / "absent.db")]) == 2
    assert "Database not found" in capsys.readouterr().err


def test_a_failing_gold_question_exits_one_and_is_named(
    sample_db: str, tmp_path, capsys, monkeypatch
):
    # The gold path is fixed inside ``main``, so the run is pointed at a
    # one-row gold file through ``evaluate``'s own ``gold_path`` parameter.
    # The gold SQL deliberately counts the wrong table, so the offline
    # backend's (correct) answer cannot match it.
    gold = _write_jsonl(
        tmp_path / "gold.jsonl",
        [
            {
                "question": ANSWERED_ELSEWHERE,
                "sql": "SELECT COUNT(*) FROM products",
                "ordered": False,
            }
        ],
    )
    real_evaluate = evaluate.evaluate
    monkeypatch.setattr(
        evaluate,
        "evaluate",
        lambda db_path, use_llm: real_evaluate(db_path, use_llm, gold_path=gold),
    )

    assert evaluate.main(["--db", sample_db]) == 1
    out = capsys.readouterr().out
    assert "execution accuracy: 0/1 (0%)" in out
    assert "Failures:" in out
    assert ANSWERED_ELSEWHERE in out


def test_a_tripped_precision_guard_exits_one_at_full_accuracy(
    sample_db: str, tmp_path, capsys
):
    guards = _write_jsonl(
        tmp_path / "precision.jsonl",
        [{"question": ANSWERED, "reason": "deliberately answerable, to trip the guard"}],
    )

    assert evaluate.main(["--db", sample_db, "--precision", guards]) == 1
    out = capsys.readouterr().out
    # Accuracy is untouched, which is the point: only the guard can fail this run.
    assert "(100%)" in out
    assert "Failures:" not in out
    assert "1 unexpected match" in out


def test_a_broken_paraphrase_pair_exits_one_at_full_accuracy(
    sample_db: str, tmp_path, capsys
):
    pairs = _write_jsonl(
        tmp_path / "paraphrases.jsonl",
        [{"canonical": ANSWERED, "paraphrase": ANSWERED_ELSEWHERE}],
    )

    assert evaluate.main(["--db", sample_db, "--paraphrases", pairs]) == 1
    out = capsys.readouterr().out
    assert "(100%)" in out
    assert "Failures:" not in out
    assert "Paraphrase robustness: 0/1" in out


def test_a_known_gap_does_not_fail_the_run(sample_db: str, tmp_path):
    # The same broken pair, documented as a known gap, is reported but must not
    # gate: recording a gap honestly should never turn CI red.
    pairs = _write_jsonl(
        tmp_path / "paraphrases.jsonl",
        [
            {
                "canonical": ANSWERED,
                "paraphrase": ANSWERED_ELSEWHERE,
                "known_gap": "deliberately different question, recorded as a gap",
            }
        ],
    )

    assert evaluate.main(["--db", sample_db, "--paraphrases", pairs]) == 0
