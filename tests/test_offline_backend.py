"""Tests for the offline rule-based backend and end-to-end generation."""

import os

import pytest

from nl2sql import generator
from nl2sql.llm import NoRuleMatchError, OfflineBackend

DB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "store.db")


def assert_rounds_to(reported: float, exact: float, places: int) -> None:
    """Assert ``reported`` is ``exact`` correctly rounded to ``places`` places.

    Compared against a half-unit-in-the-last-place tolerance rather than against
    Python's ``round``, because the two disagree on exact halves: Python rounds
    half to even (``round(56.25, 1)`` is ``56.2``) while SQLite's ``ROUND``
    rounds half away from zero (``56.3``). Both are correct roundings of the
    same quotient, and which convention a given cell lands on depends entirely
    on the data, so pinning the SQL to Python's would make these tests fail on a
    data change that broke nothing.

    The property actually under test is that the figure a query reports is
    consistent with the counts printed beside it, and the tolerance states that
    directly. It stays tight in practice: at one decimal place it admits only
    the two neighbours of an exact half, and a single value everywhere else.
    """
    tolerance = 0.5 * 10.0**-places
    # A small epsilon absorbs the binary-float error in `exact` itself, which is
    # a quotient of two floats and can land a hair outside a tolerance it is
    # mathematically inside.
    assert abs(reported - exact) <= tolerance + 1e-9, (
        f"{reported} is not {exact} rounded to {places} decimal place(s)"
    )


def test_offline_matches_known_question():
    sql = OfflineBackend().to_sql("Show revenue by category", schema="")
    assert "GROUP BY p.category" in sql
    assert sql.lower().startswith("select")


def test_offline_raises_on_unknown_question():
    with pytest.raises(ValueError):
        OfflineBackend().to_sql("What is the meaning of life?", schema="")


@pytest.mark.parametrize(
    "question, fragment",
    [
        ("What is the total revenue?", "SUM(oi.quantity * oi.unit_price)"),
        ("How many orders do we have?", "FROM orders"),
        ("How many products are in the catalog?", "FROM products"),
    ],
)
def test_offline_matches_aggregate_questions(question, fragment):
    sql = OfflineBackend().to_sql(question, schema="")
    assert sql.lower().startswith("select")
    assert fragment in sql


def test_specific_rule_wins_over_broad_order_count():
    # "How many orders ... last 30 days" must hit the date-scoped rule, not the
    # broad order-count rule that also contains the phrase "how many orders".
    sql = OfflineBackend().to_sql(
        "How many orders were placed in the last 30 days?", schema=""
    )
    assert "-30 day" in sql


def test_top_products_by_revenue_is_distinct_from_units():
    # "by revenue" must rank on quantity * unit_price, not units sold, and must
    # not be swallowed by the "best selling product" (units) rule.
    revenue_sql = OfflineBackend().to_sql(
        "What are the top 5 products by revenue?", schema=""
    )
    assert "SUM(oi.quantity * oi.unit_price)" in revenue_sql
    assert "LIMIT 5" in revenue_sql

    units_sql = OfflineBackend().to_sql("What is the best selling product?", schema="")
    assert "SUM(oi.quantity) AS units_sold" in units_sql
    assert revenue_sql != units_sql


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_top_products_by_revenue():
    ans = generator.answer_question(DB, "What are the top 5 products by revenue?")
    assert ans.result.columns == ["name", "revenue"]
    assert len(ans.result.rows) == 5
    revenues = [row[1] for row in ans.result.rows]
    assert revenues == sorted(revenues, reverse=True)


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_offline():
    ans = generator.answer_question(DB, "How many customers do we have?")
    assert ans.result.columns == ["customer_count"]
    assert ans.result.rows[0][0] == 120


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_order_count():
    ans = generator.answer_question(DB, "How many orders do we have?")
    assert ans.result.columns == ["order_count"]
    assert ans.result.rows[0][0] == 900


@pytest.mark.parametrize(
    "question",
    [
        "Show month-over-month revenue growth in 2024.",
        "What was the revenue growth each month?",
        "Break down monthly sales growth.",
    ],
)
def test_offline_matches_revenue_growth_phrasings(question):
    # The growth rule uses a window function; several natural phrasings should
    # all resolve to it.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "LAG(revenue) OVER (ORDER BY month)" in sql
    assert sql.lower().startswith("with")


@pytest.mark.parametrize(
    "question",
    [
        "Show revenue by quarter in 2024.",
        "What was revenue per quarter?",
        "Break down quarterly sales.",
    ],
)
def test_offline_matches_revenue_by_quarter_phrasings(question):
    # Several quarterly phrasings should resolve to the quarter-bucketing rule,
    # which derives the quarter from the month rather than a (nonexistent)
    # SQLite quarter function.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "GROUP BY quarter" in sql
    assert "/ 3" in sql  # month -> quarter integer arithmetic
    assert sql.lower().startswith("select")


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_revenue_by_quarter():
    # All sample orders fall in 2024, so every quarter is represented exactly
    # once, ordered Q1..Q4, and the quarter totals must sum to total revenue.
    ans = generator.answer_question(DB, "Show revenue by quarter in 2024.")
    assert ans.result.columns == ["quarter", "revenue"]
    quarters = [row[0] for row in ans.result.rows]
    assert quarters == ["2024-Q1", "2024-Q2", "2024-Q3", "2024-Q4"]

    quarter_total = round(sum(row[1] for row in ans.result.rows), 2)
    total = generator.answer_question(DB, "What is the total revenue?")
    assert quarter_total == total.result.rows[0][0]


@pytest.mark.parametrize(
    "question",
    [
        "Show revenue by day of week.",
        "What are sales by weekday?",
        "Break down revenue by day of the week.",
    ],
)
def test_offline_matches_revenue_by_weekday_phrasings(question):
    # Several day-of-week phrasings should resolve to the weekday-bucketing rule,
    # which maps SQLite's numeric strftime('%w') weekday to a readable name via a
    # CASE expression and orders by the numeric weekday (calendar order).
    sql = OfflineBackend().to_sql(question, schema="")
    assert "strftime('%w'" in sql
    assert "WHEN 1 THEN 'Monday'" in sql
    assert sql.lower().startswith("select")


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_revenue_by_weekday():
    # Orders span a full year, so all seven weekdays are present, returned in
    # Sunday..Saturday order, and the weekday totals must sum to total revenue.
    ans = generator.answer_question(DB, "Show revenue by day of week.")
    assert ans.result.columns == ["weekday", "revenue"]
    weekdays = [row[0] for row in ans.result.rows]
    assert weekdays == [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ]

    weekday_total = round(sum(row[1] for row in ans.result.rows), 2)
    total = generator.answer_question(DB, "What is the total revenue?")
    assert weekday_total == total.result.rows[0][0]


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_revenue_growth():
    # The first month has no prior month, so its revenue_change is NULL; every
    # later month reports the signed change from the month before it.
    ans = generator.answer_question(DB, "Show month-over-month revenue growth in 2024.")
    assert ans.result.columns == ["month", "revenue", "revenue_change"]
    assert len(ans.result.rows) == 12

    assert ans.result.rows[0][2] is None
    for (_, revenue, change), (_, prev_revenue, _) in zip(
        ans.result.rows[1:], ans.result.rows[:-1], strict=True
    ):
        assert change == round(revenue - prev_revenue, 2)


@pytest.mark.parametrize(
    "question",
    [
        "How has revenue by category changed month over month?",
        "Show monthly revenue by category.",
        "What is the revenue trend for each category?",
        "Break down category sales over time.",
    ],
)
def test_offline_matches_category_revenue_trend_phrasings(question):
    # The category-trend rule keeps both dimensions. PARTITION BY category is
    # the load-bearing detail: it is what stops the lag walking across the
    # category boundary, so asserting on it (rather than just "a window
    # function appears") is what makes this test able to fail usefully.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "PARTITION BY category" in sql
    assert "GROUP BY category, month" in sql


def test_category_trend_does_not_shadow_its_single_dimension_neighbours():
    # The two rules this one sits ahead of each answer a *subset* of the same
    # question, so a mis-ordering here would not raise -- it would silently
    # return a table with a dimension missing. Both directions are pinned.
    backend = OfflineBackend()

    trend = backend.to_sql("How has revenue by category changed month over month?", "")
    assert "PARTITION BY category" in trend

    # No category word: still the whole-business growth rule.
    growth = backend.to_sql("Show month-over-month revenue growth in 2024.", "")
    assert "PARTITION BY category" not in growth
    assert "LAG(revenue) OVER (ORDER BY month)" in growth

    # No time word: still the single-number-per-category breakdown.
    by_category = backend.to_sql("Show revenue by category", "")
    assert "GROUP BY p.category" in by_category
    assert "LAG(" not in by_category


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_category_revenue_trend():
    # Every category sells in all 12 months of the sample data, so the result is
    # a full 4 x 12 grid. Each category's series starts with NULL changes (no
    # prior month) and every later row's change must be measured against the
    # month before it *within the same category*.
    ans = generator.answer_question(
        DB, "How has revenue by category changed month over month?"
    )
    assert ans.result.columns == [
        "category",
        "month",
        "revenue",
        "revenue_change",
        "revenue_change_pct",
    ]
    assert len(ans.result.rows) == 48

    by_category: dict[str, list[tuple]] = {}
    for row in ans.result.rows:
        by_category.setdefault(row[0], []).append(row)

    assert len(by_category) == 4
    for rows in by_category.values():
        assert len(rows) == 12
        assert [row[1] for row in rows] == sorted(row[1] for row in rows)

        first = rows[0]
        assert first[3] is None and first[4] is None

        for current, previous in zip(rows[1:], rows[:-1], strict=True):
            assert current[3] == round(current[2] - previous[2], 2)
            assert current[4] == round(
                100.0 * (current[2] - previous[2]) / previous[2], 1
            )


@pytest.mark.parametrize(
    "question",
    [
        "What percentage of revenue comes from each category?",
        "Show revenue share by category.",
        "What share of total sales does each category represent?",
        "Break down revenue by category as a percentage.",
    ],
)
def test_offline_matches_revenue_share_by_category_phrasings(question):
    # Several share/percentage phrasings resolve to the share-of-total rule,
    # which uses SUM(revenue) OVER () as the grand-total denominator.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "SUM(revenue) OVER ()" in sql
    assert "pct_of_total" in sql
    assert sql.lower().startswith("with")


def test_revenue_share_does_not_shadow_plain_revenue_by_category():
    # A bare "revenue by category" question (no share/percentage word) must
    # still route to the simpler non-window rule, not the share rule.
    plain = OfflineBackend().to_sql("Show revenue by category", schema="")
    assert "OVER ()" not in plain
    assert "pct_of_total" not in plain


@pytest.mark.parametrize(
    "question",
    [
        "What is the average order value by region?",
        "Show average order value per region.",
        "Break down avg order value by region.",
    ],
)
def test_offline_matches_avg_order_value_by_region_phrasings(question):
    # Several phrasings should resolve to the region-scoped AOV rule, which
    # averages per-order totals (computed in a subquery) grouped by region.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "GROUP BY c.region" in sql
    assert "AVG(order_total)" in sql
    assert sql.lower().startswith("select")


@pytest.mark.parametrize(
    "question",
    [
        "Who is the top-spending customer in each region?",
        "Show the highest spending customer per region.",
        "For each region, who is the top customer?",
        "Best customer in each region.",
    ],
)
def test_offline_matches_top_customer_per_region_phrasings(question):
    # Per-region top-spender phrasings resolve to the greatest-N-per-group rule,
    # which ranks customers inside each region with a PARTITION BY window and
    # keeps only the top rank per region.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "PARTITION BY region" in sql
    assert "ROW_NUMBER()" in sql
    assert "WHERE rn = 1" in sql
    assert sql.lower().startswith("with")


def test_top_customer_per_region_does_not_shadow_global_top_spenders():
    # A per-region question hits the partitioned rule; the global "top 5
    # customers by spend" question (no region word) must still route to the
    # simpler LIMIT-5 rule, which does not partition or filter by rank.
    per_region = OfflineBackend().to_sql(
        "Who is the top-spending customer in each region?", schema=""
    )
    global_top = OfflineBackend().to_sql("Which 5 customers spent the most?", schema="")
    assert "PARTITION BY region" in per_region
    assert "PARTITION BY" not in global_top
    assert "LIMIT 5" in global_top
    assert per_region != global_top


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_top_customer_per_region():
    # Exactly one winner per region (the sample data has four regions), and each
    # winner must genuinely be the maximum spender within their own region.
    import sqlite3

    ans = generator.answer_question(
        DB, "Who is the top-spending customer in each region?"
    )
    assert ans.result.columns == ["region", "name", "total_spent"]

    regions = [row[0] for row in ans.result.rows]
    assert regions == sorted(regions)
    assert len(regions) == len(set(regions))  # one row per region

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        for region, _name, total_spent in ans.result.rows:
            region_max = conn.execute(
                """
                SELECT MAX(spend) FROM (
                    SELECT ROUND(SUM(oi.quantity * oi.unit_price), 2) AS spend
                    FROM customers c
                    JOIN orders o ON o.customer_id = c.id
                    JOIN order_items oi ON oi.order_id = o.id
                    WHERE c.region = ?
                    GROUP BY c.id
                )
                """,
                (region,),
            ).fetchone()[0]
            assert total_spent == region_max
    finally:
        conn.close()


def test_avg_order_value_by_region_does_not_shadow_plain_aov():
    # A bare "average order value" question (no region word) must still route to
    # the simpler overall rule that returns a single average_order_value figure.
    plain = OfflineBackend().to_sql("What is the average order value?", schema="")
    assert "average_order_value" in plain
    assert "region" not in plain.lower()


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_avg_order_value_by_region():
    # Every seeded customer has one of four regions and all regions receive
    # orders, so the result has exactly four rows, ordered by descending AOV.
    # Each region's AOV must equal its own revenue divided by its order count,
    # confirming the average is taken over orders (not order-item rows).
    import sqlite3

    ans = generator.answer_question(DB, "What is the average order value by region?")
    assert ans.result.columns == ["region", "avg_order_value"]
    assert len(ans.result.rows) == 4

    values = [row[1] for row in ans.result.rows]
    assert values == sorted(values, reverse=True)

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        for region, avg_order_value in ans.result.rows:
            revenue, order_count = conn.execute(
                """
                SELECT SUM(oi.quantity * oi.unit_price), COUNT(DISTINCT o.id)
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                JOIN customers c ON c.id = o.customer_id
                WHERE c.region = ?
                """,
                (region,),
            ).fetchone()
            assert_rounds_to(avg_order_value, revenue / order_count, 2)
    finally:
        conn.close()


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_revenue_share_by_category():
    # Every category is present exactly once; the percentages are computed from
    # the rounded per-category revenue over the grand total, so they sum to
    # ~100 (within rounding), rows are revenue-descending, and the category
    # revenues sum to total revenue.
    ans = generator.answer_question(
        DB, "What percentage of revenue comes from each category?"
    )
    assert ans.result.columns == ["category", "revenue", "pct_of_total"]

    revenues = [row[1] for row in ans.result.rows]
    assert revenues == sorted(revenues, reverse=True)

    pct_total = sum(row[2] for row in ans.result.rows)
    assert abs(pct_total - 100.0) < 0.5

    category_total = round(sum(revenues), 2)
    total = generator.answer_question(DB, "What is the total revenue?")
    assert category_total == total.result.rows[0][0]


@pytest.mark.parametrize(
    "question",
    [
        "How many unique customers placed an order each month in 2024?",
        "Show distinct customers per month in 2024.",
        "How many active buyers did we have each month in 2024?",
    ],
)
def test_offline_matches_unique_customers_per_month_phrasings(question):
    # Several "monthly active buyers" phrasings resolve to the distinct-customer
    # rule, which counts each customer once per month via COUNT(DISTINCT ...).
    sql = OfflineBackend().to_sql(question, schema="")
    assert "COUNT(DISTINCT o.customer_id)" in sql
    assert "GROUP BY month" in sql
    assert sql.lower().startswith("select")


def test_unique_customers_does_not_shadow_customer_count_or_signups():
    # A bare "how many customers" must still hit the simple total-count rule, and
    # "new customers by month" must still hit the signup rule -- neither should be
    # swallowed by the distinct-buyers-per-month rule (which needs a distinctness
    # word plus a customer/buyer word).
    count_sql = OfflineBackend().to_sql("How many customers do we have?", schema="")
    assert count_sql == "SELECT COUNT(*) AS customer_count FROM customers"

    signup_sql = OfflineBackend().to_sql(
        "How many new customers signed up by month in 2024?", schema=""
    )
    assert "FROM customers" in signup_sql
    assert "signup_date" in signup_sql
    assert "COUNT(DISTINCT" not in signup_sql


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_unique_customers_per_month():
    # All sample orders fall in 2024, so every month is present exactly once in
    # calendar order. Each month's distinct-buyer count must never exceed the raw
    # order count for that month (a customer can place several orders in a month
    # but is counted once), and it is bounded by the 120-customer base.
    import sqlite3

    ans = generator.answer_question(
        DB, "How many unique customers placed an order each month in 2024?"
    )
    assert ans.result.columns == ["month", "unique_customers"]
    months = [row[0] for row in ans.result.rows]
    assert months == sorted(months)
    assert len(months) == 12

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        for month, unique_customers in ans.result.rows:
            orders_that_month = conn.execute(
                "SELECT COUNT(*) FROM orders WHERE strftime('%Y-%m', order_date) = ?",
                (month,),
            ).fetchone()[0]
            assert 0 < unique_customers <= orders_that_month
            assert unique_customers <= 120
    finally:
        conn.close()


@pytest.mark.parametrize(
    "question",
    [
        "Show revenue by region and category.",
        "Break down sales by category and region.",
        "What is revenue per region and category?",
    ],
)
def test_offline_matches_revenue_by_region_and_category_phrasings(question):
    # Questions naming BOTH region and category resolve to the two-dimensional
    # rule, which groups by region and category and joins all four tables so the
    # products (category) join is present alongside the customers (region) join.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "GROUP BY c.region, p.category" in sql
    assert "JOIN products p ON p.id = oi.product_id" in sql
    assert sql.lower().startswith("select")


def test_region_and_category_does_not_shadow_single_dimension_rules():
    # A bare "revenue by region" (no category word) must still route to the
    # one-dimension region rule, and a bare "revenue by category" (no region
    # word) to the one-dimension category rule -- neither should hit the
    # two-dimensional region+category rule.
    by_region = OfflineBackend().to_sql("Show revenue by region", schema="")
    assert "GROUP BY c.region" in by_region
    assert "p.category" not in by_region

    by_category = OfflineBackend().to_sql("Show revenue by category", schema="")
    assert "GROUP BY p.category" in by_category
    assert "c.region" not in by_category


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_revenue_by_region_and_category():
    # Every (region, category) pair that has sales appears once; rows are grouped
    # by region then revenue-descending within each region, and the full grid of
    # region+category revenues must sum to total revenue (every order item is
    # counted exactly once).
    ans = generator.answer_question(DB, "Show revenue by region and category.")
    assert ans.result.columns == ["region", "category", "revenue"]

    # Rows are ordered by region ascending, then revenue descending within it.
    from itertools import groupby

    regions_in_order = [region for region, _ in groupby(r[0] for r in ans.result.rows)]
    assert regions_in_order == sorted(regions_in_order)
    for _, group in groupby(ans.result.rows, key=lambda r: r[0]):
        revenues = [row[2] for row in group]
        assert revenues == sorted(revenues, reverse=True)

    grid_total = round(sum(row[2] for row in ans.result.rows), 2)
    total = generator.answer_question(DB, "What is the total revenue?")
    assert grid_total == total.result.rows[0][0]


@pytest.mark.parametrize(
    "question",
    [
        "Show cumulative revenue by month in 2024.",
        "What is the running total of revenue by month?",
        "Give me the running sum of sales per month.",
        "Show revenue to date by month.",
    ],
)
def test_offline_matches_cumulative_revenue_phrasings(question):
    # Several cumulative/running-total phrasings resolve to the running-total
    # rule, which carries a progressive sum with an *ordered* ROWS window frame
    # (distinct from the empty OVER () frame used for category share).
    sql = OfflineBackend().to_sql(question, schema="")
    assert "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW" in sql
    assert "cumulative_revenue" in sql
    assert sql.lower().startswith("with")


def test_cumulative_revenue_does_not_shadow_total_or_growth_rules():
    # A bare "total revenue" question (no cumulative/running word) must still hit
    # the single-figure total rule, and a "revenue growth" question must still
    # hit the month-over-month LAG rule -- neither should be swallowed by the
    # running-total rule.
    total_sql = OfflineBackend().to_sql("What is the total revenue?", schema="")
    assert total_sql == (
        "SELECT ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_revenue "
        "FROM order_items oi"
    )

    growth_sql = OfflineBackend().to_sql(
        "Show month-over-month revenue growth in 2024.", schema=""
    )
    assert "LAG(revenue) OVER (ORDER BY month)" in growth_sql
    assert "cumulative_revenue" not in growth_sql


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_cumulative_revenue():
    # All sample orders fall in 2024, so every month appears once in calendar
    # order. The running total must be monotonically non-decreasing (all monthly
    # revenues are positive), each row must equal the prior cumulative plus the
    # current month's revenue, and the final row must equal total 2024 revenue.
    ans = generator.answer_question(DB, "Show cumulative revenue by month in 2024.")
    assert ans.result.columns == ["month", "revenue", "cumulative_revenue"]
    assert len(ans.result.rows) == 12

    months = [row[0] for row in ans.result.rows]
    assert months == sorted(months)

    cumulatives = [row[2] for row in ans.result.rows]
    assert cumulatives == sorted(cumulatives)  # non-decreasing
    assert cumulatives[0] == ans.result.rows[0][1]  # first month: no prior sum
    for (_, revenue, cumulative), prev_cumulative in zip(
        ans.result.rows[1:], cumulatives[:-1], strict=True
    ):
        assert cumulative == round(prev_cumulative + revenue, 2)

    total = generator.answer_question(DB, "What is the total revenue?")
    assert cumulatives[-1] == total.result.rows[0][0]


@pytest.mark.parametrize(
    "question",
    [
        "What is the average number of items per order?",
        "average items per order",
        "avg units per order",
        "What is the mean number of units per order?",
        "What is the average basket size?",
    ],
)
def test_offline_matches_avg_units_per_order_phrasings(question):
    sql = OfflineBackend().to_sql(question, schema="")
    assert "avg_units_per_order" in sql
    # Basket size sums quantity (units), not quantity * unit_price (money).
    assert "SUM(oi.quantity)" in sql
    assert "unit_price" not in sql


def test_avg_units_per_order_distinct_from_order_value():
    # "items per order" (basket size, units) and "order value" (money) must route
    # to different rules: the units question must not be caught by the order-value
    # rule, and vice versa.
    units = OfflineBackend().to_sql("average items per order", schema="")
    value = OfflineBackend().to_sql("What is the average order value?", schema="")
    assert "avg_units_per_order" in units
    assert "average_order_value" in value
    assert units != value


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_avg_units_per_order():
    # A single figure: the mean over each order's total unit count. Verify it
    # equals total units sold divided by the number of orders, which confirms the
    # average is taken per order (after the subquery rollup) rather than over the
    # raw order-item rows.
    import sqlite3

    ans = generator.answer_question(DB, "What is the average number of items per order?")
    assert ans.result.columns == ["avg_units_per_order"]
    assert len(ans.result.rows) == 1
    avg_units = ans.result.rows[0][0]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        total_units, order_count = conn.execute(
            "SELECT SUM(quantity), COUNT(DISTINCT order_id) FROM order_items"
        ).fetchone()
    finally:
        conn.close()

    assert avg_units == round(total_units / order_count, 2)
    assert avg_units > 0


@pytest.mark.parametrize(
    "question",
    [
        "Segment customers into spend quartiles.",
        "Show customer spending quartiles.",
        "Break customers into spend tiers.",
        "Which quartile does each customer fall into by spend?",
    ],
)
def test_offline_matches_spend_quartile_phrasings(question):
    # Several segmentation phrasings resolve to the quartile rule, which buckets
    # customers into four tiers with NTILE(4) over their descending spend.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "NTILE(4) OVER (ORDER BY total_spent DESC, customer_id)" in sql
    assert "GROUP BY quartile" in sql
    assert sql.lower().startswith("with")


def test_spend_quartile_does_not_shadow_top_spenders_or_quarter():
    # "quartile" must not be confused with "quarter": a bare "top customers by
    # spend" (no quartile/tier word) must still hit the LIMIT-5 rule, and a
    # "revenue by quarter" question must still hit the quarter-bucketing rule.
    top_spenders = OfflineBackend().to_sql("Which 5 customers spent the most?", schema="")
    assert "LIMIT 5" in top_spenders
    assert "NTILE" not in top_spenders

    by_quarter = OfflineBackend().to_sql("Show revenue by quarter in 2024.", schema="")
    assert "GROUP BY quarter" in by_quarter
    assert "NTILE" not in by_quarter


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_spend_quartiles():
    # Exactly four quartiles in ascending order. NTILE makes the buckets as equal
    # in size as possible (counts differ by at most one), their customer counts
    # sum to the number of customers who have placed an order, average spend is
    # non-increasing from quartile 1 (top spenders) to quartile 4, and the
    # quartile spend totals sum to total revenue (every buying customer is
    # counted exactly once).
    import sqlite3

    ans = generator.answer_question(DB, "Segment customers into spend quartiles.")
    assert ans.result.columns == ["quartile", "customers", "total_spent", "avg_spent"]

    quartiles = [row[0] for row in ans.result.rows]
    assert quartiles == [1, 2, 3, 4]

    counts = [row[1] for row in ans.result.rows]
    assert max(counts) - min(counts) <= 1  # NTILE keeps buckets near-equal

    avgs = [row[3] for row in ans.result.rows]
    assert avgs == sorted(avgs, reverse=True)  # quartile 1 spends the most

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        buying_customers = conn.execute(
            "SELECT COUNT(DISTINCT customer_id) FROM orders"
        ).fetchone()[0]
    finally:
        conn.close()
    assert sum(counts) == buying_customers

    quartile_total = round(sum(row[2] for row in ans.result.rows), 2)
    total = generator.answer_question(DB, "What is the total revenue?")
    assert quartile_total == total.result.rows[0][0]


@pytest.mark.parametrize(
    "question",
    [
        "Which categories have above-average revenue?",
        "Show categories with above the average revenue.",
        "Which categories earn more than average?",
        "List categories that beat the average revenue.",
    ],
)
def test_offline_matches_above_average_category_phrasings(question):
    # Several "above-average" phrasings resolve to the filter rule, which keeps
    # only categories whose revenue exceeds the mean via a scalar subquery in the
    # WHERE clause rather than a window function.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "WHERE revenue > (SELECT AVG(revenue) FROM category_revenue)" in sql
    assert sql.lower().startswith("with")


def test_above_average_category_does_not_shadow_plain_or_share_category():
    # A bare "revenue by category" (no above-average word) must still route to the
    # simple non-window rule, and a "share by category" question to the
    # percentage rule -- neither should be swallowed by the above-average filter.
    plain = OfflineBackend().to_sql("Show revenue by category", schema="")
    assert "SELECT AVG(revenue)" not in plain

    share = OfflineBackend().to_sql(
        "What percentage of revenue comes from each category?", schema=""
    )
    assert "pct_of_total" in share
    assert "SELECT AVG(revenue)" not in share


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_above_average_categories():
    # The result must contain only categories whose revenue is strictly above the
    # mean category revenue, returned revenue-descending. Cross-check against an
    # independent recomputation of every category's revenue and their average, and
    # confirm the filter is a proper non-empty subset of all categories (with four
    # distinct category totals, at least one is above and at least one below the
    # mean).
    import sqlite3

    ans = generator.answer_question(DB, "Which categories have above-average revenue?")
    assert ans.result.columns == ["category", "revenue"]

    revenues = [row[1] for row in ans.result.rows]
    assert revenues == sorted(revenues, reverse=True)

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        all_categories = conn.execute(
            """
            SELECT p.category, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
            FROM products p
            JOIN order_items oi ON oi.product_id = p.id
            GROUP BY p.category
            """
        ).fetchall()
    finally:
        conn.close()

    mean_revenue = sum(rev for _, rev in all_categories) / len(all_categories)
    expected = {cat for cat, rev in all_categories if rev > mean_revenue}
    returned = {row[0] for row in ans.result.rows}

    assert returned == expected
    assert 0 < len(returned) < len(all_categories)  # a proper, non-empty subset


@pytest.mark.parametrize(
    "question",
    [
        "What is the median order value?",
        "Show me the median order total.",
        "What's the median basket?",
        "For order value, what is the median?",
    ],
)
def test_offline_matches_median_order_value_phrasings(question):
    # Several "median" phrasings resolve to the LIMIT/OFFSET middle-row rule,
    # which is how a median is computed in SQLite (there is no MEDIAN function).
    sql = OfflineBackend().to_sql(question, schema="")
    assert "median_order_value" in sql
    assert "LIMIT 2 - (SELECT COUNT(*) FROM order_totals) % 2" in sql


def test_median_and_average_order_value_do_not_shadow_each_other():
    # The two rules answer different questions over the same per-order rollup and
    # must stay distinct: "average" must not be routed to the median rule, and
    # "median" must not fall through to the average rule.
    average = OfflineBackend().to_sql("What is the average order value?", schema="")
    assert "average_order_value" in average
    assert "OFFSET" not in average

    median = OfflineBackend().to_sql("What is the median order value?", schema="")
    assert "median_order_value" in median


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_median_order_value():
    # Cross-check the SQL median against an independent Python computation over
    # every order total, and assert the defining property of a median: half the
    # orders fall at or below it. The sample DB has an even number of orders, so
    # this also exercises the two-middle-rows branch of the LIMIT expression.
    import sqlite3
    import statistics

    ans = generator.answer_question(DB, "What is the median order value?")
    assert ans.result.columns == ["median_order_value"]
    median = ans.result.rows[0][0]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        totals = [
            row[0]
            for row in conn.execute(
                """
                SELECT SUM(oi.quantity * oi.unit_price)
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.id
                """
            )
        ]
    finally:
        conn.close()

    assert len(totals) % 2 == 0  # even count -> averages the two middle values
    assert median == round(statistics.median(totals), 2)
    assert sum(1 for t in totals if t <= median) >= len(totals) / 2

    # The distribution is right-skewed, so the median should sit below the mean;
    # this is the reason both rules exist rather than one replacing the other.
    average = generator.answer_question(DB, "What is the average order value?")
    assert median < average.result.rows[0][0]


@pytest.mark.parametrize(
    "question",
    [
        "Which products are most frequently bought together?",
        "What products are often purchased together?",
        "Show me the market basket pairs.",
        "Which product pairs co-occur most?",
    ],
)
def test_offline_matches_bought_together_phrasings(question):
    # Every affinity/market-basket phrasing resolves to the self-join rule and
    # not to a product-count or basket-size rule.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "FROM order_items oi1" in sql
    assert "oi1.product_id < oi2.product_id" in sql
    assert "COUNT(DISTINCT oi1.order_id)" in sql


def test_bought_together_does_not_shadow_basket_size():
    # "basket size" (units per order) and "market basket" (product affinity) are
    # different questions; each must route to its own rule.
    affinity = OfflineBackend().to_sql(
        "Which products are frequently bought together?", schema=""
    )
    assert "orders_together" in affinity

    basket = OfflineBackend().to_sql("What is the average basket size?", schema="")
    assert "avg_units_per_order" in basket
    assert affinity != basket


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_bought_together():
    # Cross-check the self-join affinity query against an independent Python
    # computation: for every order, count each unordered pair of distinct
    # products once, then confirm the SQL returns the same top pairs by
    # co-occurring order count (with the same deterministic tiebreak).
    import sqlite3
    from collections import Counter
    from itertools import combinations

    ans = generator.answer_question(
        DB, "Which products are most frequently bought together?"
    )
    assert ans.result.columns == ["product_a", "product_b", "orders_together"]
    assert len(ans.result.rows) == 5

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        names_by_id = dict(conn.execute("SELECT id, name FROM products"))
        order_products: dict[int, set[int]] = {}
        for order_id, product_id in conn.execute(
            "SELECT order_id, product_id FROM order_items"
        ):
            order_products.setdefault(order_id, set()).add(product_id)
    finally:
        conn.close()

    # Mirror the SQL exactly: each unordered pair is keyed by product *id* order
    # (oi1.product_id < oi2.product_id), and the displayed a/b names follow that
    # id order -- not alphabetical order.
    pair_counts: Counter[tuple[str, str]] = Counter()
    for product_ids in order_products.values():
        for id_a, id_b in combinations(sorted(product_ids), 2):
            pair_counts[(names_by_id[id_a], names_by_id[id_b])] += 1

    expected = sorted(
        pair_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
    )[:5]
    expected_rows = [(a, b, count) for (a, b), count in expected]
    got_rows = [(row[0], row[1], row[2]) for row in ans.result.rows]
    assert got_rows == expected_rows


@pytest.mark.parametrize(
    "question",
    [
        "What is the average customer lifespan?",
        "Show average customer tenure in days.",
        "How long do customers stay active on average?",
        "What is the typical customer lifespan?",
    ],
)
def test_offline_matches_customer_lifespan_phrasings(question):
    # Several lifespan/tenure phrasings resolve to the date-arithmetic rule, which
    # measures each customer's first-to-last-order span with julianday() date
    # differences (SQLite has no DATEDIFF) and averages those spans.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "julianday(MAX(order_date))" in sql
    assert "avg_customer_lifespan_days" in sql
    assert sql.lower().startswith("with")


def test_customer_lifespan_does_not_shadow_customer_count():
    # "customer lifespan" (a date-span metric) must not collide with the plain
    # "how many customers" count rule; each routes to its own rule.
    lifespan = OfflineBackend().to_sql("What is the average customer lifespan?", schema="")
    count = OfflineBackend().to_sql("How many customers do we have?", schema="")
    assert "avg_customer_lifespan_days" in lifespan
    assert count == "SELECT COUNT(*) AS customer_count FROM customers"
    assert lifespan != count


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_customer_lifespan():
    # A single figure: the mean per-customer first-to-last-order span in days.
    # Cross-check against an independent Python recomputation over each buyer's
    # order dates, and confirm the span is bounded by the one-year data window
    # (all orders fall in calendar 2024, so no customer's span can reach 366 days)
    # and is strictly positive (customers place multiple orders across the year).
    import sqlite3
    from datetime import date

    ans = generator.answer_question(DB, "What is the average customer lifespan?")
    assert ans.result.columns == ["avg_customer_lifespan_days"]
    assert len(ans.result.rows) == 1
    avg_days = ans.result.rows[0][0]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        dates_by_customer: dict[int, list[date]] = {}
        for customer_id, order_date in conn.execute(
            "SELECT customer_id, order_date FROM orders"
        ):
            dates_by_customer.setdefault(customer_id, []).append(
                date.fromisoformat(order_date)
            )
    finally:
        conn.close()

    spans = [
        (max(dates) - min(dates)).days for dates in dates_by_customer.values()
    ]
    expected = round(sum(spans) / len(spans), 1)
    assert avg_days == expected
    assert 0 < avg_days < 366


@pytest.mark.parametrize(
    "question",
    [
        "Which customers haven't ordered in the last 90 days?",
        "List at-risk customers.",
        "Show lapsed customers.",
        "Which customers have not placed an order recently?",
        "Find inactive customers.",
    ],
)
def test_offline_matches_at_risk_customers_phrasings(question):
    # Several churn/recency phrasings resolve to the at-risk rule, which keeps
    # customers whose most recent order predates a cutoff anchored to the
    # dataset's newest order (reproducible) rather than the wall-clock today().
    sql = OfflineBackend().to_sql(question, schema="")
    assert "WITH customer_last_order AS" in sql
    assert "MAX(o.order_date) AS last_order_date" in sql
    assert "date((SELECT MAX(order_date) FROM orders), '-90 day')" in sql
    assert sql.lower().startswith("with")


def test_at_risk_customers_does_not_shadow_repeat_or_recent_orders():
    # "at-risk customers" (a per-customer recency filter) must not collide with
    # the repeat-customer count rule or the global recent-orders count rule;
    # each routes to its own rule.
    at_risk = OfflineBackend().to_sql(
        "Which customers haven't ordered in the last 90 days?", schema=""
    )
    assert "last_order_date" in at_risk

    repeat = OfflineBackend().to_sql("How many repeat customers are there?", schema="")
    assert "repeat_customers" in repeat
    assert "last_order_date" not in repeat

    recent = OfflineBackend().to_sql(
        "How many orders were placed in the last 30 days?", schema=""
    )
    assert "recent_orders" in recent
    assert "-30 day" in recent
    assert "customer_last_order" not in recent


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_at_risk_customers():
    # Every returned customer's last order must fall strictly before the 90-day
    # cutoff (computed independently), the rows must be ordered by last order date
    # then customer id, and the result must be a proper, non-empty subset of the
    # buying customers -- cross-checked against a direct recomputation.
    import sqlite3

    ans = generator.answer_question(
        DB, "Which customers haven't ordered in the last 90 days?"
    )
    assert ans.result.columns == ["customer_id", "name", "last_order_date"]

    keys = [(row[2], row[0]) for row in ans.result.rows]  # (last_order_date, id)
    assert keys == sorted(keys)

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        cutoff = conn.execute(
            "SELECT date((SELECT MAX(order_date) FROM orders), '-90 day')"
        ).fetchone()[0]
        expected = conn.execute(
            """
            SELECT c.id, MAX(o.order_date)
            FROM customers c
            JOIN orders o ON o.customer_id = c.id
            GROUP BY c.id
            HAVING MAX(o.order_date) < ?
            """,
            (cutoff,),
        ).fetchall()
        buying_customers = conn.execute(
            "SELECT COUNT(DISTINCT customer_id) FROM orders"
        ).fetchone()[0]
    finally:
        conn.close()

    for _customer_id, _name, last_order_date in ans.result.rows:
        assert last_order_date < cutoff

    assert {row[0] for row in ans.result.rows} == {cid for cid, _ in expected}
    assert 0 < len(ans.result.rows) < buying_customers  # proper, non-empty subset


@pytest.mark.parametrize(
    "question",
    [
        "Which customers have never placed an order?",
        "Which customers signed up but never ordered?",
        "List the customers who have never bought anything.",
        "Which customers never made a purchase?",
        "Who has never ordered?",
        "How many customers have never ordered?",
    ],
)
def test_offline_matches_never_ordered_phrasings(question):
    # Every phrasing that names the never-buying population reaches the anti-join
    # rule, including the "how many" one -- see the shadowing test below for why
    # that phrasing in particular is worth pinning.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "WHERE NOT EXISTS" in sql
    assert "days_since_signup" in sql


def test_never_ordered_does_not_collide_with_customer_count_or_at_risk():
    # The two neighbours this rule is most likely to be confused with, in both
    # directions.
    #
    # Ahead of the customer-count rule: "how many customers have never ordered?"
    # matches the broad `.*how many (?:customers|users)` counter as well, and
    # first-rule-wins is the only thing keeping it from being answered with the
    # total customer count -- 120 rather than 5, a plausible number for a
    # question nobody asked.
    #
    # Behind the at-risk rule: "never ordered" and "hasn't ordered in the last
    # 90 days" are different populations (no relationship at all vs. one that
    # has gone quiet), and the at-risk rule's inner join means it structurally
    # cannot return a never-buyer. The period-scoped phrasings must therefore
    # keep reaching it rather than being captured here.
    backend = OfflineBackend()

    never = backend.to_sql("How many customers have never ordered?", schema="")
    assert "WHERE NOT EXISTS" in never
    assert "customer_count" not in never

    count = backend.to_sql("How many customers do we have?", schema="")
    assert count == "SELECT COUNT(*) AS customer_count FROM customers"

    for question in (
        "Which customers haven't ordered in the last 90 days?",
        "Show customers with no orders in the last 90 days.",
        "List at-risk customers.",
    ):
        at_risk = backend.to_sql(question, schema="")
        assert "last_order_date" in at_risk
        assert "NOT EXISTS" not in at_risk


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_never_ordered_customers():
    # The returned set must be exactly the complement of the buying customers,
    # ordered by signup date then id, with days_since_signup measured against the
    # newest order in the data -- all cross-checked against direct recomputation
    # rather than against the rule's own SQL.
    import sqlite3

    ans = generator.answer_question(DB, "Which customers have never placed an order?")
    assert ans.result.columns == [
        "customer_id",
        "name",
        "signup_date",
        "days_since_signup",
    ]

    keys = [(row[2], row[0]) for row in ans.result.rows]  # (signup_date, id)
    assert keys == sorted(keys)

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        all_customers = conn.execute("SELECT id, signup_date FROM customers").fetchall()
        buyers = {
            row[0] for row in conn.execute("SELECT DISTINCT customer_id FROM orders")
        }
        last_order = conn.execute("SELECT MAX(order_date) FROM orders").fetchone()[0]
    finally:
        conn.close()

    signup_by_id = dict(all_customers)
    expected = {cid for cid, _ in all_customers} - buyers
    assert {row[0] for row in ans.result.rows} == expected
    assert 0 < len(ans.result.rows) < len(all_customers)  # proper, non-empty subset

    # days_since_signup is whole days from signup to the dataset's newest order,
    # recomputed here in Python so the assertion does not lean on julianday().
    from datetime import date

    anchor = date.fromisoformat(last_order)
    for customer_id, _name, signup_date, days in ans.result.rows:
        assert signup_date == signup_by_id[customer_id]
        assert days == (anchor - date.fromisoformat(signup_date)).days


@pytest.mark.parametrize(
    "question",
    [
        "What is the average order value by month in 2024?",
        "Show average order value per month.",
        "How has monthly average order value trended?",
        "What was the avg order value each month?",
    ],
)
def test_offline_matches_monthly_avg_order_value_phrasings(question):
    # Several monthly-AOV phrasings resolve to the time-series rule, which
    # averages per-order totals (computed in a CTE) grouped by month.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "WITH order_totals AS" in sql
    assert "GROUP BY month" in sql
    assert sql.lower().startswith("with")


def test_monthly_avg_order_value_does_not_shadow_overall_or_region_rules():
    # A bare "average order value" must still route to the overall rule, and an
    # "average order value by region" to the region rule -- the monthly rule
    # only claims questions that name a month/over-time dimension.
    overall = OfflineBackend().to_sql("What is the average order value?", schema="")
    assert overall.lower().startswith("select")
    assert "GROUP BY month" not in overall

    by_region = OfflineBackend().to_sql(
        "What is the average order value by region?", schema=""
    )
    assert "GROUP BY c.region" in by_region
    assert "GROUP BY month" not in by_region


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_monthly_avg_order_value():
    # All sample orders fall in 2024, so all 12 months appear in calendar order.
    # Each month's value is cross-checked against an independent Python
    # recomputation: average of that month's per-order totals, rounded to cents.
    import sqlite3
    from collections import defaultdict

    ans = generator.answer_question(
        DB, "What is the average order value by month in 2024?"
    )
    assert ans.result.columns == ["month", "avg_order_value"]
    months = [row[0] for row in ans.result.rows]
    assert months == [f"2024-{m:02d}" for m in range(1, 13)]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        totals_by_month: dict[str, list[float]] = defaultdict(list)
        for month, order_total in conn.execute(
            """
            SELECT strftime('%Y-%m', o.order_date) AS month,
                   SUM(oi.quantity * oi.unit_price) AS order_total
            FROM orders o
            JOIN order_items oi ON oi.order_id = o.id
            GROUP BY o.id
            """
        ):
            totals_by_month[month].append(order_total)
    finally:
        conn.close()

    for month, avg_value in ans.result.rows:
        totals = totals_by_month[month]
        expected = round(sum(totals) / len(totals), 2)
        assert avg_value == expected


def test_time_between_orders_uses_partitioned_lag():
    # The purchase-cadence rule must use a per-customer (PARTITION BY) LAG so
    # gaps never span two different customers, and must not be swallowed by the
    # broad order-count rule that also mentions "orders".
    sql = OfflineBackend().to_sql(
        "What is the average time between orders?", schema=""
    )
    assert "PARTITION BY o.customer_id" in sql
    assert "LAG(o.order_date)" in sql
    assert "julianday" in sql
    # Not the plain order-count fallback.
    assert sql != "SELECT COUNT(*) AS order_count FROM orders"


def test_time_between_orders_does_not_shadow_order_count():
    # A bare "how many orders" must still route to the order-count rule, proving
    # the cadence rule's matcher is specific to between-orders phrasing.
    count_sql = OfflineBackend().to_sql("How many orders do we have?", schema="")
    assert count_sql == "SELECT COUNT(*) AS order_count FROM orders"


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_time_between_orders():
    # The single average is cross-checked against an independent Python
    # recomputation: for each customer, sort their order dates and sum the
    # day-gaps between consecutive orders, then average every gap across all
    # customers (customers with a single order contribute no gap).
    import sqlite3
    from collections import defaultdict
    from datetime import date

    ans = generator.answer_question(DB, "What is the average time between orders?")
    assert ans.result.columns == ["avg_days_between_orders"]
    assert len(ans.result.rows) == 1

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        dates_by_customer: dict[int, list[str]] = defaultdict(list)
        for customer_id, order_date in conn.execute(
            "SELECT customer_id, order_date FROM orders"
        ):
            dates_by_customer[customer_id].append(order_date)
    finally:
        conn.close()

    gaps: list[int] = []
    for order_dates in dates_by_customer.values():
        parsed = sorted(date.fromisoformat(d) for d in order_dates)
        gaps.extend(
            (parsed[i] - parsed[i - 1]).days for i in range(1, len(parsed))
        )

    expected = round(sum(gaps) / len(gaps), 1)
    assert ans.result.rows[0][0] == expected


@pytest.mark.parametrize(
    "question",
    [
        "What is the average revenue per customer?",
        "Show revenue per customer.",
        "What is ARPU?",
        "What is the mean spend per customer?",
        "average sales per customer",
    ],
)
def test_offline_matches_arpu_phrasings(question):
    # Several ARPU phrasings resolve to the per-customer-rollup rule, which
    # averages each customer's total spend (a CTE grouped by customer) rather
    # than averaging orders or raw order-item rows.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "WITH customer_revenue AS" in sql
    assert "avg_revenue_per_customer" in sql
    assert sql.lower().startswith("with")


def test_arpu_does_not_shadow_order_value_or_top_spenders():
    # ARPU (revenue per customer) must stay distinct from average order value
    # (revenue per order) and from the top-spenders ranking: a bare "average
    # order value" question must still route to the per-order rule, and "top 5
    # customers" to the LIMIT-5 ranking -- neither should hit the ARPU rule.
    arpu = OfflineBackend().to_sql("What is the average revenue per customer?", schema="")
    assert "avg_revenue_per_customer" in arpu

    aov = OfflineBackend().to_sql("What is the average order value?", schema="")
    assert "average_order_value" in aov
    assert "avg_revenue_per_customer" not in aov

    top = OfflineBackend().to_sql("Which 5 customers spent the most?", schema="")
    assert "LIMIT 5" in top
    assert "customer_revenue" not in top


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_arpu():
    # A single summary row. ARPU is cross-checked against an independent Python
    # recomputation over each customer's total spend, and must strictly exceed
    # average order value on this data (customers place several orders each), the
    # property that makes ARPU and AOV different metrics rather than one figure.
    import sqlite3
    from collections import defaultdict

    ans = generator.answer_question(DB, "What is the average revenue per customer?")
    assert ans.result.columns == [
        "paying_customers",
        "total_revenue",
        "avg_revenue_per_customer",
    ]
    assert len(ans.result.rows) == 1
    paying_customers, total_revenue, arpu = ans.result.rows[0]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        revenue_by_customer: dict[int, float] = defaultdict(float)
        for customer_id, line_total in conn.execute(
            """
            SELECT o.customer_id, oi.quantity * oi.unit_price
            FROM orders o
            JOIN order_items oi ON oi.order_id = o.id
            """
        ):
            revenue_by_customer[customer_id] += line_total
    finally:
        conn.close()

    per_customer = list(revenue_by_customer.values())
    assert paying_customers == len(per_customer)
    assert total_revenue == round(sum(per_customer), 2)
    assert arpu == round(sum(per_customer) / len(per_customer), 2)

    # ARPU divides by customers, AOV by orders, so ARPU must be the larger figure.
    aov = generator.answer_question(DB, "What is the average order value?")
    assert arpu > aov.result.rows[0][0]


@pytest.mark.parametrize(
    "question",
    [
        "Show the distribution of orders per customer.",
        "What is the distribution of the number of orders?",
        "How many orders does each customer place?",
        "orders per customer",
        "order-count distribution",
    ],
)
def test_offline_matches_orders_per_customer_distribution_phrasings(question):
    # Every phrasing must route to the nested-aggregation histogram rule: an
    # inner per-customer COUNT wrapped by an outer GROUP BY over those counts.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "WITH orders_per_customer AS" in sql
    assert "COUNT(*) AS order_count" in sql
    assert "GROUP BY order_count" in sql
    assert "ORDER BY order_count" in sql


def test_orders_per_customer_does_not_shadow_order_or_customer_counts():
    # The distribution rule must be specific enough that bare count questions
    # still fall through to their own broad rules.
    order_count_sql = OfflineBackend().to_sql("How many orders do we have?", schema="")
    assert order_count_sql == "SELECT COUNT(*) AS order_count FROM orders"

    customer_count_sql = OfflineBackend().to_sql(
        "How many customers do we have?", schema=""
    )
    assert "FROM customers" in customer_count_sql
    assert "order_count" not in customer_count_sql


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_orders_per_customer_distribution():
    # The histogram is cross-checked against an independent Python recomputation:
    # count each customer's orders, then count how many customers share each
    # order count. Rows must come back ordered by order_count ascending.
    import sqlite3
    from collections import Counter

    ans = generator.answer_question(
        DB, "Show the distribution of orders per customer."
    )
    assert ans.result.columns == ["order_count", "customers"]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        orders_by_customer = Counter(
            customer_id
            for (customer_id,) in conn.execute("SELECT customer_id FROM orders")
        )
    finally:
        conn.close()

    expected = sorted(Counter(orders_by_customer.values()).items())
    assert [tuple(row) for row in ans.result.rows] == expected
    # Every customer that placed an order is accounted for exactly once.
    assert sum(customers for _, customers in ans.result.rows) == len(orders_by_customer)


@pytest.mark.parametrize(
    "question",
    [
        "What is the best-selling product in each category?",
        "Show the top selling product per category.",
        "Best product by category",
        "Which category's best-selling products lead in units?",
    ],
)
def test_best_selling_product_per_category_routes_to_partition_rule(question):
    # Every phrasing must route to the greatest-N-per-group rule that ranks
    # products within each category, not the global single-product rule.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "PARTITION BY category" in sql
    assert "WHERE rn = 1" in sql


def test_best_selling_per_category_does_not_shadow_global_best_seller():
    # A bare "best selling product" question (no category) must still fall
    # through to the single-product global ranking, not the per-category rule.
    sql = OfflineBackend().to_sql("What is the best selling product?", schema="")
    assert "PARTITION BY category" not in sql
    assert "LIMIT 1" in sql


@pytest.mark.parametrize(
    "question",
    [
        "What is the best-selling product in each region?",
        "Show the top selling product per region.",
        "Best product by region",
        "Which region's best-selling product is which?",
    ],
)
def test_best_selling_product_per_region_routes_to_region_rule(question):
    # Region lives on `customers`, so this rule is a different query from the
    # per-category one, not a parameter swap: it partitions by region.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "PARTITION BY region" in sql
    assert "WHERE rn = 1" in sql


@pytest.mark.parametrize(
    "question",
    [
        "What are the top 3 products per region?",
        "What is the worst-selling product in each region?",
        "Which are the bottom products in each region?",
    ],
)
def test_per_region_best_seller_declines_questions_it_cannot_answer(question):
    # A rank-1 units query cannot answer "top 3" or a worst-seller question, and
    # returning one anyway would be a well-formed table for a different question.
    with pytest.raises(NoRuleMatchError):
        OfflineBackend().to_sql(question, schema="")


def test_per_region_rule_does_not_capture_neighbouring_questions():
    # The global and per-category best-seller rules, and the per-region top
    # *customer* rule, all share words with this one and must keep their own SQL.
    backend = OfflineBackend()
    assert "region_product_units" not in backend.to_sql(
        "What is the best selling product?", schema=""
    )
    assert "region_product_units" not in backend.to_sql(
        "What is the best-selling product in each category?", schema=""
    )
    assert "region_product_units" not in backend.to_sql(
        "Who is the top-spending customer in each region?", schema=""
    )


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_best_selling_product_per_region():
    # Recompute the winners in Python from the raw tables: units per
    # (region, product), then the max per region with the smaller product id
    # winning ties -- the same tiebreak the SQL states in its ORDER BY.
    import sqlite3

    ans = generator.answer_question(DB, "What is the best-selling product in each region?")
    assert ans.result.columns == ["region", "name", "units_sold"]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            """
            SELECT c.region, p.id, p.name, SUM(oi.quantity)
            FROM order_items oi
            JOIN orders o ON o.id = oi.order_id
            JOIN customers c ON c.id = o.customer_id
            JOIN products p ON p.id = oi.product_id
            GROUP BY c.region, p.id
            """
        ).fetchall()
        regions = {r[0] for r in conn.execute("SELECT region FROM customers")}
    finally:
        conn.close()

    winners: dict[str, tuple[int, int, str]] = {}
    for region, pid, name, units in rows:
        best = winners.get(region)
        if best is None or (units, -pid) > (best[0], -best[1]):
            winners[region] = (units, pid, name)
    expected = [(region, winners[region][2], winners[region][0]) for region in sorted(winners)]

    assert [tuple(row) for row in ans.result.rows] == expected
    assert {row[0] for row in ans.result.rows} == regions  # no region dropped


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_best_selling_product_per_category():
    # Cross-check the per-category winner against an independent Python
    # recomputation: sum units per product, then pick the max-units product in
    # each category (ties broken by product id, matching the SQL tiebreaker).
    import sqlite3

    ans = generator.answer_question(
        DB, "What is the best-selling product in each category?"
    )
    assert ans.result.columns == ["category", "name", "units_sold"]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            """
            SELECT p.category, p.id, p.name, SUM(oi.quantity) AS units
            FROM products p
            JOIN order_items oi ON oi.product_id = p.id
            GROUP BY p.id
            """
        ).fetchall()
    finally:
        conn.close()

    winners: dict[str, tuple] = {}
    for category, pid, name, units in rows:
        # Higher units win; on a tie the smaller product id wins.
        best = winners.get(category)
        if best is None or (units, -pid) > (best[0], -best[1]):
            winners[category] = (units, pid, name)
    expected = [
        (category, winners[category][2], winners[category][0])
        for category in sorted(winners)
    ]

    assert [tuple(row) for row in ans.result.rows] == expected
    # One winner per category, and every category is represented.
    assert len(ans.result.rows) == len(winners)


@pytest.mark.parametrize(
    "question",
    [
        "How much revenue comes from new vs returning customers?",
        "Split revenue between new and returning customers.",
        "Show revenue from new versus returning customers.",
        "Break down sales by first-time vs repeat customers.",
    ],
)
def test_offline_matches_new_vs_returning_phrasings(question):
    # Several new-vs-returning phrasings resolve to the revenue-attribution rule,
    # which labels each order as a customer's first ('new') or a later one
    # ('returning') with a per-customer ROW_NUMBER, then sums revenue per label.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "PARTITION BY customer_id" in sql
    assert "THEN 'new'" in sql
    assert "GROUP BY customer_type" in sql
    assert sql.lower().startswith("with")


def test_new_vs_returning_does_not_shadow_repeat_customer_count():
    # The new-vs-returning revenue split names "returning customers", but a bare
    # "how many repeat customers" question must still route to the simple count
    # rule -- the split rule only claims the new-vs-returning contrast phrasing.
    split = OfflineBackend().to_sql(
        "How much revenue comes from new vs returning customers?", schema=""
    )
    assert "customer_type" in split

    repeat = OfflineBackend().to_sql("How many repeat customers are there?", schema="")
    assert repeat == (
        "SELECT COUNT(*) AS repeat_customers FROM ( "
        "SELECT customer_id FROM orders GROUP BY customer_id "
        "HAVING COUNT(*) > 1 )"
    )
    assert split != repeat


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_new_vs_returning_revenue():
    # Exactly two labelled buckets returned alphabetically ('new', 'returning').
    # Each customer contributes exactly one 'new' order (their first), so the new
    # order count must equal the number of buying customers; the two buckets'
    # order counts must sum to the total order count and their revenues to total
    # revenue -- every order is counted once. Cross-check against an independent
    # Python recomputation that labels each order by first-order date per customer.
    import sqlite3

    ans = generator.answer_question(
        DB, "How much revenue comes from new vs returning customers?"
    )
    assert ans.result.columns == ["customer_type", "orders", "revenue"]

    types = [row[0] for row in ans.result.rows]
    assert types == ["new", "returning"]
    by_type = {row[0]: (row[1], row[2]) for row in ans.result.rows}

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        buying_customers = conn.execute(
            "SELECT COUNT(DISTINCT customer_id) FROM orders"
        ).fetchone()[0]
        order_totals = conn.execute(
            """
            SELECT o.customer_id, o.id, o.order_date,
                   SUM(oi.quantity * oi.unit_price) AS order_total
            FROM orders o
            JOIN order_items oi ON oi.order_id = o.id
            GROUP BY o.id
            """
        ).fetchall()
    finally:
        conn.close()

    # One 'new' order per buying customer.
    assert by_type["new"][0] == buying_customers

    # Independent recomputation: the first order (by date, then id) per customer
    # is 'new', the rest 'returning'.
    first_order_id: dict[int, tuple] = {}
    for customer_id, order_id, order_date, _total in order_totals:
        key = (order_date, order_id)
        if customer_id not in first_order_id or key < first_order_id[customer_id]:
            first_order_id[customer_id] = key

    expected = {"new": [0, 0.0], "returning": [0, 0.0]}
    for customer_id, order_id, order_date, total in order_totals:
        label = "new" if (order_date, order_id) == first_order_id[customer_id] else "returning"
        expected[label][0] += 1
        expected[label][1] += total

    for label in ("new", "returning"):
        assert by_type[label][0] == expected[label][0]
        assert by_type[label][1] == round(expected[label][1], 2)

    # The two buckets partition every order and all revenue.
    total_orders = sum(by_type[label][0] for label in by_type)
    total_revenue = round(sum(by_type[label][1] for label in by_type), 2)
    assert total_orders == len(order_totals)
    total = generator.answer_question(DB, "What is the total revenue?")
    assert total_revenue == total.result.rows[0][0]


@pytest.mark.parametrize(
    "question",
    [
        "Show monthly cohort retention.",
        "What does our customer retention look like?",
        "Break customers into cohorts by first order month.",
        "How many customers are retained after their first purchase?",
    ],
)
def test_offline_matches_cohort_retention_phrasings(question):
    # The cohort rule owns the cohort/retention vocabulary. It buckets customers
    # by the month of their first order and reports, per month offset, what share
    # of that cohort was active again.
    sql = OfflineBackend().to_sql(question, schema="")
    assert sql.lower().startswith("with")
    assert "cohort_month" in sql
    assert "month_offset" in sql
    assert "COUNT(DISTINCT a.customer_id)" in sql


def test_cohort_retention_does_not_shadow_neighbouring_customer_rules():
    # The cohort rule is registered first, so this is the direction of shadowing
    # that actually needs guarding: it claims only the cohort/retention wording,
    # so questions about repeat customers, lapsed customers, and the
    # new-vs-returning split must still reach their own rules further down --
    # all four concern the same customers but answer different things.
    cohort = OfflineBackend().to_sql("Show monthly cohort retention.", schema="")
    repeat = OfflineBackend().to_sql("How many repeat customers are there?", schema="")
    lapsed = OfflineBackend().to_sql(
        "Which customers haven't ordered in the last 90 days?", schema=""
    )
    split = OfflineBackend().to_sql(
        "How much revenue comes from new vs returning customers?", schema=""
    )

    assert "repeat_customers" in repeat
    assert "cohort_month" not in lapsed
    assert "customer_type" in split
    assert len({cohort, repeat, lapsed, split}) == 4


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_cohort_retention():
    # Verified three ways: (1) structural invariants that must hold for any
    # cohort grid -- offset 0 is a cohort's own first month, so its retention is
    # 100% and its active count equals the cohort size; offsets are never
    # negative; and the cohort sizes sum to the number of buying customers;
    # (2) retention_pct is consistent with its own numerator and denominator;
    # (3) an independent Python recomputation straight from the raw orders.
    import sqlite3
    from collections import defaultdict

    ans = generator.answer_question(DB, "Show monthly cohort retention.")
    assert ans.result.columns == [
        "cohort_month",
        "month_offset",
        "cohort_size",
        "active_customers",
        "retention_pct",
    ]
    rows = [tuple(row) for row in ans.result.rows]
    assert rows, "the cohort grid should not be empty"

    # Rows arrive as a stable grid: cohort ascending, then offset ascending.
    assert rows == sorted(rows, key=lambda row: (row[0], row[1]))

    sizes: dict[str, int] = {}
    for cohort_month, offset, cohort_size, active, pct in rows:
        assert offset >= 0, "a customer cannot be active before their first order"
        assert 0 < active <= cohort_size
        assert_rounds_to(pct, 100.0 * active / cohort_size, 1)
        # cohort_size is a property of the cohort, so it is identical in every
        # cell of that cohort's row.
        assert sizes.setdefault(cohort_month, cohort_size) == cohort_size
        if offset == 0:
            assert active == cohort_size
            assert pct == 100.0

    # Every cohort has an offset-0 baseline row.
    assert {row[0] for row in rows if row[1] == 0} == set(sizes)

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        buying_customers = conn.execute(
            "SELECT COUNT(DISTINCT customer_id) FROM orders"
        ).fetchone()[0]
        raw_orders = conn.execute("SELECT customer_id, order_date FROM orders").fetchall()
    finally:
        conn.close()

    # The cohorts partition the set of customers who have ever ordered.
    assert sum(sizes.values()) == buying_customers

    # Independent recomputation from the raw orders.
    first_month: dict[int, str] = {}
    active_months: dict[int, set[str]] = defaultdict(set)
    for customer_id, order_date in raw_orders:
        month = order_date[:7]
        active_months[customer_id].add(month)
        if customer_id not in first_month or month < first_month[customer_id]:
            first_month[customer_id] = month

    def month_number(month: str) -> int:
        """Absolute month index, so subtracting two gives a whole-month gap."""
        return int(month[:4]) * 12 + int(month[5:7])

    expected_sizes: dict[str, int] = defaultdict(int)
    for cohort in first_month.values():
        expected_sizes[cohort] += 1

    expected_active: dict[tuple[str, int], int] = defaultdict(int)
    for customer_id, months in active_months.items():
        cohort = first_month[customer_id]
        for month in months:
            expected_active[(cohort, month_number(month) - month_number(cohort))] += 1

    expected_cells = sorted(expected_active.items())
    # The four counted columns are compared exactly; the derived percentage goes
    # through assert_rounds_to, since the recomputation here rounds with Python's
    # convention and the query with SQLite's -- see that helper for why the two
    # disagree on exact halves.
    assert [row[:4] for row in rows] == [
        (cohort, offset, expected_sizes[cohort], active)
        for (cohort, offset), active in expected_cells
    ]
    for row, ((cohort, _), active) in zip(rows, expected_cells, strict=True):
        assert_rounds_to(row[4], 100.0 * active / expected_sizes[cohort], 1)


@pytest.mark.parametrize(
    "question",
    [
        "Score customers into RFM segments.",
        "Build an RFM segmentation of our customer base.",
        "Rank customers by recency, frequency, and monetary value.",
        "Show each customer's recency frequency and monetary scores.",
    ],
)
def test_offline_matches_rfm_phrasings(question):
    # The RFM rule owns the acronym and the spelled-out three-measure phrasing.
    sql = OfflineBackend().to_sql(question, schema="")
    assert sql.lower().startswith("with")
    assert "NTILE(5)" in sql
    assert "rfm_cell" in sql


def test_rfm_scores_order_recency_opposite_to_frequency_and_monetary():
    # The one thing that is easy to get wrong and invisible in the output: a
    # high score must always mean "good", so recency (where a smaller gap is
    # better) sorts DESC while frequency and monetary sort ASC.
    sql = OfflineBackend().to_sql("Score customers into RFM segments.", schema="")
    assert "NTILE(5) OVER ( ORDER BY r.recency_days DESC, r.customer_id )" in sql
    assert "NTILE(5) OVER ( ORDER BY r.frequency ASC, r.customer_id )" in sql
    assert "NTILE(5) OVER ( ORDER BY r.monetary ASC, r.customer_id )" in sql


def test_rfm_does_not_shadow_quartile_or_at_risk_rules():
    # RFM composes the recency and monetary lenses that two neighbouring rules
    # own individually, so both must still reach their own patterns: the
    # quartile rule (monetary-only buckets) and the at-risk rule (recency-only
    # filter). All three concern customer value but answer different questions.
    backend = OfflineBackend()
    rfm = backend.to_sql("Score customers into RFM segments.", schema="")
    quartiles = backend.to_sql("Segment customers into spend quartiles.", schema="")
    at_risk = backend.to_sql("Which customers haven't ordered in the last 90 days?", schema="")

    assert "NTILE(4)" in quartiles and "rfm_cell" not in quartiles
    assert "last_order_date" in at_risk and "NTILE" not in at_risk
    assert len({rfm, quartiles, at_risk}) == 3


def _ntile(sorted_ids: list[int], buckets: int) -> dict[int, int]:
    """Reproduce SQL ``NTILE`` in Python: map each id to its 1-based bucket.

    ``NTILE`` splits ``n`` ordered rows into ``buckets`` groups as equal in size
    as possible, giving the first ``n % buckets`` groups one extra row rather
    than distributing the remainder evenly. Recomputing that rule here — instead
    of assuming the groups divide evenly — is what makes the test independent of
    how many customers the sample database happens to contain.
    """
    total = len(sorted_ids)
    base, remainder = divmod(total, buckets)
    assignment: dict[int, int] = {}
    index = 0
    for bucket in range(1, buckets + 1):
        size = base + (1 if bucket <= remainder else 0)
        for identifier in sorted_ids[index : index + size]:
            assignment[identifier] = bucket
        index += size
    return assignment


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_rfm_segmentation():
    # Verified two ways: (1) structural invariants that must hold for any RFM
    # grid -- one row per buying customer, every score in 1..5, the cell string
    # being the three scores concatenated, and the rows ranked by spend; and
    # (2) an independent Python recomputation of all three measures and all
    # three NTILE assignments straight from the raw orders.
    import sqlite3
    from collections import defaultdict
    from datetime import date

    ans = generator.answer_question(DB, "Score customers into RFM segments.")
    assert ans.result.columns == [
        "name",
        "recency_days",
        "frequency",
        "monetary",
        "r_score",
        "f_score",
        "m_score",
        "rfm_cell",
    ]
    rows = [tuple(row) for row in ans.result.rows]
    assert rows, "the RFM table should not be empty"

    for _name, recency, frequency, monetary, r, f, m, cell in rows:
        assert recency >= 0
        assert frequency >= 1
        assert monetary > 0
        assert {r, f, m} <= {1, 2, 3, 4, 5}
        assert cell == f"{r}{f}{m}"

    # Ranked by spend, so the ordering is part of the answer.
    assert [row[3] for row in rows] == sorted((row[3] for row in rows), reverse=True)

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        raw = conn.execute(
            "SELECT o.customer_id, o.id, o.order_date, oi.quantity, oi.unit_price "
            "FROM orders o JOIN order_items oi ON oi.order_id = o.id"
        ).fetchall()
        names = dict(conn.execute("SELECT id, name FROM customers").fetchall())
        as_of = conn.execute("SELECT MAX(order_date) FROM orders").fetchone()[0]
    finally:
        conn.close()

    last_order: dict[int, str] = {}
    order_ids: dict[int, set[int]] = defaultdict(set)
    spend: dict[int, float] = defaultdict(float)
    for customer_id, order_id, order_date, quantity, unit_price in raw:
        last_order[customer_id] = max(last_order.get(customer_id, ""), order_date)
        order_ids[customer_id].add(order_id)
        spend[customer_id] += quantity * unit_price

    anchor = date.fromisoformat(as_of)
    recency = {
        customer_id: (anchor - date.fromisoformat(latest)).days
        for customer_id, latest in last_order.items()
    }
    frequency = {customer_id: len(ids) for customer_id, ids in order_ids.items()}
    monetary = {customer_id: round(total, 2) for customer_id, total in spend.items()}
    customers = sorted(recency)
    assert len(rows) == len(customers)

    r_score = _ntile(sorted(customers, key=lambda c: (-recency[c], c)), 5)
    f_score = _ntile(sorted(customers, key=lambda c: (frequency[c], c)), 5)
    m_score = _ntile(sorted(customers, key=lambda c: (monetary[c], c)), 5)

    expected_rows = [
        (
            names[customer_id],
            recency[customer_id],
            frequency[customer_id],
            monetary[customer_id],
            r_score[customer_id],
            f_score[customer_id],
            m_score[customer_id],
            f"{r_score[customer_id]}{f_score[customer_id]}{m_score[customer_id]}",
        )
        for customer_id in sorted(customers, key=lambda c: (-monetary[c], c))
    ]
    assert rows == expected_rows


@pytest.mark.parametrize(
    "question",
    [
        "Which products grew or declined in the second half of 2024?",
        "Compare product revenue in the first half of 2024 with the rest of the year.",
        "Show me first half vs second half sales by product.",
        "Break product revenue into H1 and H2.",
        "Give me half-over-half revenue by product.",
    ],
)
def test_offline_matches_half_over_half_phrasings(question):
    sql = OfflineBackend().to_sql(question, schema="")
    assert "h1_revenue" in sql and "h2_revenue" in sql
    assert "CASE WHEN o.order_date < '2024-07-01'" in sql


def test_half_over_half_does_not_shadow_quarter_or_top_products():
    # The half comparison and the quarterly time series both slice revenue by a
    # date range, and both this rule and the top-products rule mention products
    # and revenue. Each pair must keep routing to its own pattern.
    backend = OfflineBackend()

    quarter_sql = backend.to_sql("Show revenue by quarter in 2024.", schema="")
    assert "'2024-Q'" in quarter_sql
    assert "h1_revenue" not in quarter_sql

    top_products_sql = backend.to_sql("What are the top 5 products by revenue?", schema="")
    assert "LIMIT 5" in top_products_sql
    assert "h1_revenue" not in top_products_sql

    half_sql = backend.to_sql(
        "Which products grew or declined in the second half of 2024?", schema=""
    )
    assert "'2024-Q'" not in half_sql and "LIMIT" not in half_sql


def test_half_over_half_keeps_products_sold_in_only_one_half():
    """``ELSE 0`` is what keeps an appeared/vanished product in the result.

    With ``ELSE NULL`` the untouched half would be NULL, the subtraction would
    yield NULL, and the products with the most extreme change would sort out of
    the answer they exist to surface. Pinning the branch keeps that from being
    "simplified" away later.
    """
    sql = OfflineBackend().to_sql("Show half-over-half revenue by product.", schema="")
    assert sql.count("ELSE 0 END") == 2
    assert "ELSE NULL" not in sql
    # The percentage, unlike the absolute change, must decline to divide by zero.
    assert "NULLIF(h1_revenue, 0)" in sql


def test_end_to_end_half_over_half_product_revenue():
    import sqlite3
    from collections import defaultdict

    ans = generator.answer_question(
        DB, "Which products grew or declined in the second half of 2024?"
    )
    assert ans.result.columns == [
        "product",
        "h1_revenue",
        "h2_revenue",
        "revenue_change",
        "pct_change",
    ]
    rows = [tuple(row) for row in ans.result.rows]
    assert rows, "the half-over-half table should not be empty"

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        raw = conn.execute(
            "SELECT p.name, o.order_date, oi.quantity, oi.unit_price "
            "FROM products p "
            "JOIN order_items oi ON oi.product_id = p.id "
            "JOIN orders o ON o.id = oi.order_id"
        ).fetchall()
    finally:
        conn.close()

    h1: dict[str, float] = defaultdict(float)
    h2: dict[str, float] = defaultdict(float)
    for name, order_date, quantity, unit_price in raw:
        if not ("2024-01-01" <= order_date < "2025-01-01"):
            continue
        half = h1 if order_date < "2024-07-01" else h2
        half[name] += quantity * unit_price

    products = sorted(set(h1) | set(h2))
    expected = sorted(
        (
            (
                name,
                round(h1[name], 2),
                round(h2[name], 2),
                round(h2[name] - h1[name], 2),
            )
            for name in products
        ),
        key=lambda row: (-row[3], row[0]),
    )
    assert [row[:4] for row in rows] == expected

    for name, first_half, second_half, change, pct in rows:
        # The two halves must partition the year: nothing double-counted, and
        # nothing (an order in neither half) dropped.
        assert round(first_half + second_half, 2) == round(
            h1[name] + h2[name], 2
        )
        assert change == round(second_half - first_half, 2)
        # Rounded to one decimal by SQL, so compare within half a step.
        assert pct == pytest.approx(100.0 * change / first_half, abs=0.05)


def test_revenue_concentration_phrasings_route_to_the_pareto_rule():
    """The concentration vocabulary must not fall through to a neighbouring rule.

    "Top 20% of customers" reads like the top-spenders rule and "quintile" reads
    like the quartiles rule, so these phrasings are the ones most likely to be
    silently reabsorbed if the catalog is reordered later.
    """
    backend = OfflineBackend()
    for question in (
        "What share of revenue comes from the top 20% of customers?",
        "Show revenue concentration by customer quintile.",
        "Run a Pareto analysis of customer revenue.",
        "Is our revenue an 80/20 split?",
    ):
        sql = backend.to_sql(question, schema="")
        assert "NTILE(5)" in sql, question
        assert "cumulative_share_pct" in sql, question


def test_revenue_concentration_ntile_ordering_is_descending_and_tie_broken():
    """Quintile 1 must be the *top* spenders, and bucketing must be repeatable.

    An ASC ordering would silently invert the whole table -- the numbers still
    look plausible, they just describe the bottom 20% -- and without the
    customer_id tiebreak two customers on identical revenue could land in
    different buckets from run to run.
    """
    sql = OfflineBackend().to_sql(
        "Show revenue concentration by customer quintile.", schema=""
    )
    assert "NTILE(5) OVER (ORDER BY revenue DESC, customer_id)" in " ".join(sql.split())


def test_end_to_end_revenue_concentration():
    import sqlite3

    ans = generator.answer_question(
        DB, "What share of revenue comes from the top 20% of customers?"
    )
    assert ans.result.columns == [
        "quintile",
        "customers",
        "revenue",
        "revenue_share_pct",
        "cumulative_share_pct",
    ]
    rows = [tuple(row) for row in ans.result.rows]
    assert [row[0] for row in rows] == [1, 2, 3, 4, 5]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        per_customer = [
            revenue
            for (revenue,) in conn.execute(
                "SELECT SUM(oi.quantity * oi.unit_price) "
                "FROM orders o JOIN order_items oi ON oi.order_id = o.id "
                "GROUP BY o.customer_id"
            )
        ]
    finally:
        conn.close()

    # Every buying customer is bucketed exactly once, and NTILE splits them into
    # groups as equal in size as possible (sizes differ by at most one).
    assert sum(row[1] for row in rows) == len(per_customer)
    assert max(row[1] for row in rows) - min(row[1] for row in rows) <= 1

    # The quintiles partition revenue: their shares sum to 100% and the
    # cumulative column is the running sum of the per-quintile shares.
    total_revenue = sum(per_customer)
    assert sum(row[2] for row in rows) == pytest.approx(total_revenue, abs=0.05)
    assert rows[-1][4] == pytest.approx(100.0, abs=0.05)
    running = 0.0
    for _, _, _, share, cumulative in rows:
        running += share
        assert cumulative == pytest.approx(running, abs=0.05)

    # Quintile 1 holds the top spenders, so revenue must decline monotonically.
    revenues = [row[2] for row in rows]
    assert revenues == sorted(revenues, reverse=True)


@pytest.mark.parametrize(
    "question",
    [
        "Show the 7-day moving average of daily revenue.",
        "What is the rolling average of daily sales?",
        "Plot smoothed daily revenue.",
        "Show a trailing mean of daily revenue.",
    ],
)
def test_offline_matches_moving_average_phrasings(question):
    # All the smoothed-trend phrasings must land on the bounded-frame window
    # rule, built over the recursive calendar spine.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "ROWS BETWEEN 6 PRECEDING AND CURRENT ROW" in sql, question
    assert sql.lower().startswith("with recursive"), question


def test_moving_average_fills_calendar_gaps():
    """The spine join must be a LEFT JOIN with zero-fill.

    An inner join would drop days with no orders, silently widening the
    "7-day" window to whatever span holds seven *selling* days — the exact
    defect the calendar spine exists to prevent.
    """
    sql = " ".join(
        OfflineBackend()
        .to_sql("Show the 7-day moving average of daily revenue.", schema="")
        .split()
    )
    assert "LEFT JOIN daily d ON d.day = c.day" in sql
    assert "COALESCE(d.revenue, 0)" in sql


def test_moving_average_does_not_shadow_neighbouring_rules():
    """The new vocabulary must not absorb nearby average/window questions.

    "Moving average" shares words with the AOV rules ("average") and sits next
    to the cumulative rule in the catalog, so these are the questions most at
    risk of being re-routed if the matcher is ever loosened.
    """
    backend = OfflineBackend()

    cumulative = backend.to_sql("Show cumulative revenue by month in 2024.", schema="")
    assert "UNBOUNDED PRECEDING" in cumulative
    assert "6 PRECEDING" not in cumulative

    aov = backend.to_sql("What is the average order value?", schema="")
    assert "average_order_value" in aov

    weekday = backend.to_sql("Show revenue by day of week.", schema="")
    assert "weekday" in weekday


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_moving_average():
    import sqlite3
    from datetime import date, timedelta

    ans = generator.answer_question(
        DB, "Show the 7-day moving average of daily revenue."
    )
    assert ans.result.columns == ["day", "revenue", "avg_7day_revenue"]
    rows = [tuple(row) for row in ans.result.rows]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        daily = dict(
            conn.execute(
                "SELECT o.order_date, SUM(oi.quantity * oi.unit_price) "
                "FROM orders o JOIN order_items oi ON oi.order_id = o.id "
                "GROUP BY o.order_date"
            )
        )
        ((first, last),) = conn.execute(
            "SELECT MIN(order_date), MAX(order_date) FROM orders"
        )
    finally:
        conn.close()

    # The calendar spine must cover every day from first to last order,
    # consecutively, with no gaps — including days that had no orders.
    start, end = date.fromisoformat(first), date.fromisoformat(last)
    expected_days = [
        (start + timedelta(days=offset)).isoformat()
        for offset in range((end - start).days + 1)
    ]
    assert [row[0] for row in rows] == expected_days
    assert len(rows) > len(daily), (
        "expected at least one zero-order day; if the sample data ever fills "
        "every calendar day this gap-fill assertion needs a synthetic fixture"
    )

    # Recompute the zero-filled series and the trailing window independently:
    # each avg_7day_revenue must equal the mean of that day and the (up to) six
    # days before it.
    unrounded = [daily.get(day, 0.0) for day in expected_days]
    for index, (_, revenue, avg7) in enumerate(rows):
        assert revenue == pytest.approx(unrounded[index], abs=0.01)
        window = unrounded[max(0, index - 6) : index + 1]
        assert avg7 == pytest.approx(sum(window) / len(window), abs=0.01)


@pytest.mark.parametrize(
    "question",
    [
        "How many orders contain products from more than one category?",
        "How many orders include multiple categories?",
        "How many orders span two or more categories?",
        "How many cross-category orders are there?",
    ],
)
def test_offline_matches_multi_category_order_phrasings(question):
    # "What share of orders ..." phrasings are deliberately absent: the
    # category-revenue-share rule owns share/percentage wording near
    # "category", and this rule does not contest it -- it claims the
    # count-style phrasings only (the SQL still reports the share alongside
    # the count).
    # Every phrasing must route to the basket-breadth rule: a per-order
    # DISTINCT category count filtered to genuinely mixed baskets.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "COUNT(DISTINCT p.category)" in sql
    assert "category_count > 1" in sql


def test_multi_category_rule_does_not_shadow_broad_order_count():
    # A bare order-count question must still fall through to the simple COUNT
    # rule; only the mixed-basket phrasings belong to the breadth rule. The
    # reverse shadowing is the designed-in case: the breadth question contains
    # "how many orders", so the broad rule matches it too and must lose.
    backend = OfflineBackend()
    plain = backend.to_sql("How many orders do we have?", schema="")
    assert plain == "SELECT COUNT(*) AS order_count FROM orders"

    breadth_question = "How many orders contain products from more than one category?"
    assert "category_count" in backend.to_sql(breadth_question, schema="")
    matches = backend.matching_rule_indexes(breadth_question)
    assert len(matches) == 2, (
        "expected the breadth question to match its own rule plus the shadowed "
        "broad order-count rule"
    )


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_multi_category_orders():
    # Cross-check against an independent Python recomputation: collect each
    # order's distinct categories from the raw item rows, count the orders that
    # touch more than one, and derive the share from the full orders table.
    import sqlite3

    ans = generator.answer_question(
        DB, "How many orders contain products from more than one category?"
    )
    assert ans.result.columns == ["multi_category_orders", "pct_of_orders"]
    ((multi, pct),) = [tuple(row) for row in ans.result.rows]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        categories_by_order: dict[int, set[str]] = {}
        for order_id, category in conn.execute(
            "SELECT oi.order_id, p.category FROM order_items oi "
            "JOIN products p ON p.id = oi.product_id"
        ):
            categories_by_order.setdefault(order_id, set()).add(category)
        ((total_orders,),) = conn.execute("SELECT COUNT(*) FROM orders")
    finally:
        conn.close()

    expected_multi = sum(
        1 for categories in categories_by_order.values() if len(categories) > 1
    )
    assert multi == expected_multi
    assert pct == pytest.approx(round(100.0 * expected_multi / total_orders, 1))
    # Sanity bounds: some but not all orders should mix categories -- the
    # sample generator draws products uniformly, so both extremes would signal
    # a data or query bug rather than a real distribution.
    assert 0 < multi < total_orders


@pytest.mark.parametrize(
    "question",
    [
        "What are the 10 largest orders?",
        "Show the biggest orders",
        "Top 10 orders by value",
        "Which orders had the highest value?",
    ],
)
def test_offline_matches_largest_orders_phrasings(question):
    # Every phrasing must route to the drill-down rule: one row per order,
    # ranked by its total with the order id as a deterministic tiebreaker.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "GROUP BY o.id" in sql
    assert "ORDER BY order_total DESC, o.id" in sql
    assert "LIMIT 10" in sql


def test_largest_orders_owns_its_phrasings_exclusively():
    # The largest/biggest/highest-value vocabulary is used by no other rule, so
    # the drill-down neither shadows nor is shadowed by its neighbours: the
    # broad order-count rule keeps its bare count question, and the top-N
    # customer/product ranking rules keep theirs.
    backend = OfflineBackend()
    matches = backend.matching_rule_indexes("What are the 10 largest orders?")
    assert len(matches) == 1, (
        "expected the largest-orders question to match only its own rule; "
        "a second match means another rule now contests this vocabulary"
    )
    assert backend.to_sql("How many orders do we have?", schema="") == (
        "SELECT COUNT(*) AS order_count FROM orders"
    )
    customers_sql = backend.to_sql("Which 5 customers spent the most?", schema="")
    assert "GROUP BY o.id" not in customers_sql
    products_sql = backend.to_sql("What are the top 5 products by revenue?", schema="")
    assert "GROUP BY o.id" not in products_sql


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_largest_orders():
    # Cross-check against an independent Python recomputation: total every
    # order from the raw item rows, sort by (total desc, order id), and the
    # query's top 10 must agree row for row -- ids, dates, customer names, and
    # totals alike.
    import sqlite3

    ans = generator.answer_question(DB, "What are the 10 largest orders?")
    assert ans.result.columns == ["order_id", "order_date", "customer", "order_total"]
    rows = [tuple(row) for row in ans.result.rows]
    assert len(rows) == 10

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        totals: dict[int, float] = {}
        for order_id, quantity, unit_price in conn.execute(
            "SELECT order_id, quantity, unit_price FROM order_items"
        ):
            totals[order_id] = totals.get(order_id, 0.0) + quantity * unit_price
        meta = {
            order_id: (order_date, name)
            for order_id, order_date, name in conn.execute(
                "SELECT o.id, o.order_date, c.name FROM orders o "
                "JOIN customers c ON c.id = o.customer_id"
            )
        }
    finally:
        conn.close()

    # Sort on the *rounded* total because that is what the query orders by
    # (the alias names the rounded column); the id tiebreaker keeps equal
    # totals deterministic in both implementations.
    expected = sorted(totals.items(), key=lambda kv: (-round(kv[1], 2), kv[0]))[:10]
    for (order_id, total), (row_id, row_date, row_customer, row_total) in zip(
        expected, rows, strict=True
    ):
        assert row_id == order_id
        assert (row_date, row_customer) == meta[order_id]
        assert row_total == pytest.approx(round(total, 2))

    # Ranking must be non-increasing -- a wrong sort direction would still pass
    # a set comparison, so pin the order explicitly.
    result_totals = [row[3] for row in rows]
    assert result_totals == sorted(result_totals, reverse=True)


@pytest.mark.parametrize(
    "question",
    [
        "Show revenue by price tier.",
        "What is the revenue by price band?",
        "Break down sales by price bracket.",
        "How much revenue does each price tier bring in?",
    ],
)
def test_offline_matches_price_tier_phrasings(question):
    # All price-banding phrasings resolve to the fixed-threshold CASE rule,
    # which tiers products by catalog list price (p.price), not the transacted
    # unit price.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "WHEN p.price < 20" in sql
    assert "GROUP BY price_tier" in sql
    assert "ORDER BY MIN(p.price)" in sql


def test_price_tier_does_not_shadow_other_revenue_rules():
    # "price tier" vocabulary is unique to the banding rule: plain revenue
    # breakdowns and the NTILE spend-quartile rule must be untouched by it,
    # and the tier question must match exactly one rule.
    backend = OfflineBackend()
    assert len(backend.matching_rule_indexes("Show revenue by price tier.")) == 1

    by_category = backend.to_sql("Show revenue by category", schema="")
    assert "price_tier" not in by_category

    by_region = backend.to_sql("Show revenue by region", schema="")
    assert "price_tier" not in by_region

    quartiles = backend.to_sql("Segment customers into spend quartiles.", schema="")
    assert "price_tier" not in quartiles


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_revenue_by_price_tier():
    # Cross-check against an independent Python recomputation over the raw
    # item rows: bucket each product by its catalog price, accumulate units
    # and revenue per bucket, and the query must agree tier for tier. The
    # tiers must come back cheapest-first, and their revenues must sum to
    # total revenue -- every item row lands in exactly one band.
    import sqlite3

    ans = generator.answer_question(DB, "Show revenue by price tier.")
    assert ans.result.columns == ["price_tier", "products", "units_sold", "revenue"]
    rows = [tuple(row) for row in ans.result.rows]
    assert [row[0] for row in rows] == [
        "Budget (under $20)",
        "Mid-range ($20-$39.99)",
        "Premium ($40 and up)",
    ]

    def tier(price: float) -> str:
        if price < 20:
            return "Budget (under $20)"
        if price < 40:
            return "Mid-range ($20-$39.99)"
        return "Premium ($40 and up)"

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        expected: dict[str, dict[str, float]] = {}
        seen_products: dict[str, set[int]] = {}
        for product_id, price, quantity, unit_price in conn.execute(
            "SELECT p.id, p.price, oi.quantity, oi.unit_price "
            "FROM order_items oi JOIN products p ON p.id = oi.product_id"
        ):
            band = tier(price)
            bucket = expected.setdefault(band, {"units": 0, "revenue": 0.0})
            bucket["units"] += quantity
            bucket["revenue"] += quantity * unit_price
            seen_products.setdefault(band, set()).add(product_id)
    finally:
        conn.close()

    for band, products, units, revenue in rows:
        assert products == len(seen_products[band])
        assert units == expected[band]["units"]
        assert revenue == pytest.approx(round(expected[band]["revenue"], 2))

    tier_total = round(sum(row[3] for row in rows), 2)
    total = generator.answer_question(DB, "What is the total revenue?")
    assert tier_total == pytest.approx(total.result.rows[0][0], abs=0.02)


@pytest.mark.parametrize(
    "question",
    [
        "Which customers placed an order in every quarter of 2024?",
        "Which customers ordered in all four quarters?",
        "Who bought something in each quarter of the year?",
        "Customers with orders in all 4 quarters",
    ],
)
def test_offline_matches_every_quarter_phrasings(question):
    # Every phrasing must route to the relational-division rule: a grouped
    # customer/orders join whose HAVING counts *distinct* quarters covered.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "HAVING COUNT(DISTINCT" in sql
    assert ") = 4" in sql
    assert "GROUP BY c.id" in sql


def test_every_quarter_owns_its_phrasings_exclusively():
    # The every/each/all-four-quarters vocabulary belongs to the division rule
    # alone. The revenue-by-quarter rule keeps plain "by quarter" phrasings
    # (its regex requires a revenue/sales subject), and the division rule's
    # requirement of a universal quantifier word directly before "quarter"
    # keeps it from contesting them.
    backend = OfflineBackend()
    matches = backend.matching_rule_indexes(
        "Which customers placed an order in every quarter of 2024?"
    )
    assert len(matches) == 1, (
        "expected the every-quarter question to match only its own rule; "
        "a second match means another rule now contests this vocabulary"
    )
    by_quarter = backend.to_sql("Show revenue by quarter in 2024.", schema="")
    assert "HAVING" not in by_quarter
    assert "SUM(oi.quantity * oi.unit_price)" in by_quarter


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_customers_in_every_quarter():
    # Cross-check against an independent Python recomputation: derive each
    # customer's set of covered quarters from the raw order rows, and the
    # query's qualifying customer ids -- and their per-customer order counts --
    # must agree exactly. The DISTINCT in the HAVING is what this pins: a
    # customer with many orders concentrated in fewer than four quarters must
    # not qualify however large their order count is.
    import sqlite3

    ans = generator.answer_question(
        DB, "Which customers placed an order in every quarter of 2024?"
    )
    assert ans.result.columns == ["customer_id", "customer", "region", "orders_2024"]
    rows = [tuple(row) for row in ans.result.rows]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        quarters: dict[int, set[int]] = {}
        counts: dict[int, int] = {}
        for customer_id, order_date in conn.execute(
            "SELECT customer_id, order_date FROM orders "
            "WHERE order_date >= '2024-01-01' AND order_date < '2025-01-01'"
        ):
            month = int(order_date[5:7])
            quarters.setdefault(customer_id, set()).add((month + 2) // 3)
            counts[customer_id] = counts.get(customer_id, 0) + 1
        total_customers = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
    finally:
        conn.close()

    expected_ids = {cid for cid, qs in quarters.items() if qs == {1, 2, 3, 4}}
    assert {row[0] for row in rows} == expected_ids
    for customer_id, _name, _region, orders_2024 in rows:
        assert orders_2024 == counts[customer_id]

    # Sanity bounds: with ~7.5 orders per customer drawn uniformly over the
    # year, some but not all customers should cover all four quarters -- either
    # extreme would signal a data or query bug, not a real distribution.
    assert 0 < len(rows) < total_customers

    # Readability ordering: names ascending, id breaking ties.
    assert rows == sorted(rows, key=lambda r: (r[1], r[0]))


@pytest.mark.parametrize(
    "question",
    [
        "Show revenue by category with a total row.",
        "Revenue by category, with a grand total",
        "Category revenue including a total",
        "Show category revenue with subtotals",
        "Revenue by category as a rollup",
    ],
)
def test_offline_matches_category_total_row_phrasings(question):
    # Every phrasing must route to the compound-SELECT rule: a UNION ALL that
    # appends a 'Total' row to the per-category rows.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "UNION ALL" in sql
    assert "'Total'" in sql
    assert "GROUP BY p.category" in sql


def test_category_total_row_does_not_shadow_the_plain_category_rules():
    # The total-row rule sits ahead of both the revenue-share and the plain
    # revenue-by-category rules, so this pins the boundary from both sides: a
    # question that does not ask for a total must not pick up the UNION ALL,
    # and a question that does must not be answered by the simple breakdown.
    backend = OfflineBackend()

    plain = backend.to_sql("Show revenue by category", schema="")
    assert "UNION ALL" not in plain

    share = backend.to_sql(
        "What percentage of revenue comes from each category?", schema=""
    )
    assert "UNION ALL" not in share
    assert "pct_of_total" in share

    with_total = backend.to_sql(
        "Show revenue by category with a total row.", schema=""
    )
    assert "UNION ALL" in with_total
    assert with_total != plain


def test_total_row_vocabulary_does_not_capture_total_aggregates():
    # "Total revenue" and "total orders" are the aggregate rules' own wording.
    # The total-row rule requires "total" to be qualified as a row/line, or
    # introduced by with/including/plus, so it must not contest them.
    backend = OfflineBackend()
    for question in (
        "What is the total revenue?",
        "How many orders do we have?",
        "What is the total number of orders?",
    ):
        sql = backend.to_sql(question, schema="")
        assert "UNION ALL" not in sql, question


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_category_revenue_with_total_row():
    # Two properties matter here and neither is visible in the SQL alone.
    #
    # First, the report must *foot*: the total row is derived from the same CTE
    # that produced the category rows, so its figures must equal the sum of the
    # rows printed above it exactly -- not approximately. A total recomputed
    # independently from order_items could round differently and print a total a
    # cent away from its own visible parts.
    #
    # Second, the total must land last regardless of its magnitude. It is by
    # construction the largest revenue in the result, so a plain `revenue DESC`
    # would sort it *first*; the boolean sort key is what keeps it at the
    # bottom, and only checking position proves that key is doing its job.
    ans = generator.answer_question(DB, "Show revenue by category with a total row.")
    assert ans.result.columns == ["category", "units_sold", "revenue"]
    rows = [tuple(row) for row in ans.result.rows]

    assert rows[-1][0] == "Total"
    categories, total = rows[:-1], rows[-1]
    assert len(categories) == 4
    assert "Total" not in {row[0] for row in categories}

    assert total[1] == sum(row[1] for row in categories)
    assert total[2] == pytest.approx(round(sum(row[2] for row in categories), 2))

    # The category rows keep their own revenue ranking beneath the total.
    revenues = [row[2] for row in categories]
    assert revenues == sorted(revenues, reverse=True)
    assert total[2] > max(revenues), (
        "the total must exceed every category, so its last position is a "
        "property of the sort key rather than of the data"
    )

    # Cross-check against the catalog's own total-revenue rule: two independent
    # patterns computing the same quantity must agree, up to per-category
    # rounding.
    grand = generator.answer_question(DB, "What is the total revenue?")
    assert total[2] == pytest.approx(grand.result.rows[0][0], abs=0.02)


@pytest.mark.parametrize(
    "question",
    [
        "What share of customers bought from each category?",
        "How many customers bought from each category?",
        "Show category penetration.",
        "What is the penetration of each category?",
        "Which categories cross-sell best?",
        "Cross-selling by category",
        "What percentage of buyers purchased from each category?",
        "How many shoppers ordered from each category?",
        "What percentage of customers shop in each category?",
    ],
)
def test_offline_matches_category_penetration_phrasings(question):
    # Every phrasing must reach the penetration rule, identified by the columns
    # only it produces: a de-duplicated buyer count per category against the
    # buyer base.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "penetration_pct" in sql, question
    assert "category_buyers" in sql, question


def test_category_penetration_does_not_shadow_the_revenue_share_rule():
    # The penetration rule sits immediately ahead of the revenue-share rule and
    # both are reached by "share ... category" phrasings, so this pins the
    # boundary from both sides. The distinguishing token is the customer word:
    # a share question about *revenue* must keep returning revenue percentages,
    # and a share question about *customers* must not.
    backend = OfflineBackend()

    revenue_share = backend.to_sql(
        "What percentage of revenue comes from each category?", schema=""
    )
    assert "pct_of_total" in revenue_share
    assert "penetration_pct" not in revenue_share

    customer_share = backend.to_sql(
        "What share of customers bought from each category?", schema=""
    )
    assert "penetration_pct" in customer_share
    assert "pct_of_total" not in customer_share

    # The plain breakdown and the total-row variant are unaffected.
    assert "penetration_pct" not in backend.to_sql("Show revenue by category", schema="")
    assert "penetration_pct" not in backend.to_sql(
        "Show revenue by category with a total row.", schema=""
    )


@pytest.mark.parametrize(
    "question",
    [
        "What share of customers bought from each category?",
        "What percentage of customers shop in each category?",
        "What proportion of our buyers purchase from each category?",
        "Which category has the largest share of customers?",
    ],
)
def test_revenue_share_rule_declines_a_share_of_people(question):
    # The boundary above holds today because penetration is registered first.
    # This pins it in the revenue-share pattern itself: whatever the catalog
    # order, a share whose denominator is customers must never be answered
    # with revenue percentages. Checked through every matching rule, not just
    # the winner, so a reorder cannot hide the overlap.
    backend = OfflineBackend()
    revenue_share = backend.matching_rule_indexes(
        "What percentage of revenue comes from each category?"
    )[0]
    assert revenue_share not in backend.matching_rule_indexes(question), question


@pytest.mark.parametrize(
    "question",
    [
        "What percentage of revenue comes from each category?",
        "What share of sales does each category contribute?",
        "Category share of revenue",
        "Show revenue share by category.",
    ],
)
def test_revenue_share_rule_still_answers_revenue_shares(question):
    # The decline is keyed on the people word after "share of"; a revenue or
    # sales denominator, or no stated denominator at all, keeps routing here.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "pct_of_total" in sql, question


def test_category_penetration_does_not_capture_neighbouring_customer_rules():
    # The pattern pairs a customer word with a purchase verb *and* a category
    # word. Questions carrying only some of those must keep their own rules:
    # the bare customer count, the lapsed-customer rule (customers + a purchase
    # verb, no category), and the multi-category basket-breadth rule (a
    # category and a purchase context, but counted over orders, not customers).
    backend = OfflineBackend()
    for question in (
        "How many customers do we have?",
        "Which customers haven't ordered in the last 90 days?",
        "How many orders contain products from more than one category?",
        "What is the best-selling product in each category?",
        "Which categories have above-average revenue?",
    ):
        assert "penetration_pct" not in backend.to_sql(question, schema=""), question


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_category_penetration():
    # Three properties, none of them visible in the SQL text alone.
    #
    # First, the buyer count per category must be a count of *customers*, not of
    # order lines -- the failure mode this query's DISTINCT exists to prevent
    # would push counts past the buyer base and percentages past 100.
    #
    # Second, the denominator must be the buying population, which is what the
    # returned total_buyers column asserts: it has to equal the number of
    # distinct customers in `orders`, and the percentage has to be re-derivable
    # from the two counts printed beside it.
    #
    # Third, penetration and revenue share are different measures over the same
    # categories, so the two rules must agree on the category set while being
    # free to disagree on the ranking.
    ans = generator.answer_question(
        DB, "What share of customers bought from each category?"
    )
    assert ans.result.columns == [
        "category",
        "buyers",
        "total_buyers",
        "penetration_pct",
    ]
    rows = [tuple(row) for row in ans.result.rows]
    assert len(rows) == 4

    total_customers = generator.answer_question(
        DB, "How many customers do we have?"
    ).result.rows[0][0]

    for category, buyers, total_buyers, pct in rows:
        assert 0 < buyers <= total_buyers, category
        assert total_buyers <= total_customers, category
        assert pct == pytest.approx(round(100.0 * buyers / total_buyers, 1)), category
        assert 0 < pct <= 100.0, category

    # The denominator is one number, shared by every row.
    assert len({row[2] for row in rows}) == 1

    # Ordering: penetration descending, category name breaking ties.
    assert rows == sorted(rows, key=lambda r: (-r[3], r[0]))

    # Same categories as the revenue-share rule, computed by a different query.
    share = generator.answer_question(
        DB, "What percentage of revenue comes from each category?"
    )
    assert {row[0] for row in rows} == {row[0] for row in share.result.rows}


@pytest.mark.parametrize(
    "question",
    [
        "Show the repeat purchase rate by product.",
        "What is the repeat purchase rate for each product?",
        "What is the repurchase rate by product?",
        "Which products do customers buy again?",
        "Which products get ordered again?",
        "Which products have the most repeat buyers?",
        "Which products have the most repeat customers?",
        "Which products are bought more than once?",
        "Show repeat purchases by item.",
    ],
)
def test_offline_matches_repeat_purchase_rate_phrasings(question):
    # Every phrasing must reach the product repeat-rate rule, identified by the
    # columns only it produces.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "repeat_rate_pct" in sql, question
    assert "product_customer" in sql, question


def test_repeat_purchase_rate_does_not_shadow_the_repeat_customer_rule():
    # This rule sits immediately ahead of the broad "(repeat|returning)
    # customers" rule, so the boundary is pinned from both sides. The
    # distinguishing token is the product/item word: a repeat question about
    # *products* must return the per-product rate, and one about the customer
    # base as a whole must keep returning the single business-wide count.
    backend = OfflineBackend()

    per_product = backend.to_sql("Which products have the most repeat customers?", schema="")
    assert "repeat_rate_pct" in per_product
    assert "repeat_customers" not in per_product

    business_wide = backend.to_sql("How many repeat customers are there?", schema="")
    assert "repeat_customers" in business_wide
    assert "repeat_rate_pct" not in business_wide

    # The new-vs-returning split is reached by "returning" and must be
    # unaffected: it is registered ahead of both.
    assert "customer_type" in backend.to_sql(
        "How much revenue comes from new vs returning customers?", schema=""
    )


def test_repeat_purchase_rate_does_not_capture_neighbouring_product_rules():
    # The pattern pairs repeat/again vocabulary with a product word. Product
    # questions carrying neither must keep their own rules -- in particular the
    # market-basket rule, which is also about products bought in combination but
    # measures co-purchase within one order rather than re-purchase over time.
    backend = OfflineBackend()
    for question in (
        "Which products are most frequently bought together?",
        "What are the top 5 products by revenue?",
        "What is the best selling product?",
        "What is the best-selling product in each category?",
        "How many products are in the catalog?",
        "Show revenue by price tier.",
    ):
        assert "repeat_rate_pct" not in backend.to_sql(question, schema=""), question


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_repeat_purchase_rate_by_product():
    # Three properties, none of them readable from the SQL text alone.
    #
    # First, the arithmetic: repeat_buyers is a subset of buyers, and the
    # printed percentage must be re-derivable from the two counts beside it.
    #
    # Second -- the property the query's COUNT(DISTINCT o.id) exists to
    # guarantee -- a repeat buyer of a product must have placed more than one
    # *order*. Buying three units of one product in a single basket is not a
    # repeat purchase. That makes every product's repeat_buyers bounded by the
    # business-wide repeat-customer count, which is computed by an entirely
    # different rule over the orders table alone. An implementation that
    # counted order_items rows instead would push some product past that bound.
    #
    # Third, a product's buyer base cannot exceed the number of customers who
    # placed any order at all.
    ans = generator.answer_question(DB, "Show the repeat purchase rate by product.")
    assert ans.result.columns == [
        "product",
        "buyers",
        "repeat_buyers",
        "repeat_rate_pct",
    ]
    rows = [tuple(row) for row in ans.result.rows]

    product_count = generator.answer_question(
        DB, "How many products are in the catalog?"
    ).result.rows[0][0]
    assert len(rows) == product_count

    repeat_customers = generator.answer_question(
        DB, "How many repeat customers are there?"
    ).result.rows[0][0]
    total_buyers = generator.answer_question(
        DB, "What share of customers bought from each category?"
    ).result.rows[0][2]

    for product, buyers, repeat_buyers, pct in rows:
        assert 0 < buyers <= total_buyers, product
        assert 0 <= repeat_buyers <= buyers, product
        assert repeat_buyers <= repeat_customers, product
        assert_rounds_to(pct, 100.0 * repeat_buyers / buyers, 1)

    # Ordering: rate descending, product name breaking ties.
    assert rows == sorted(rows, key=lambda r: (-r[3], r[0]))


def test_time_to_first_order_rule_is_not_shadowed():
    # The activation rule sits behind cohort retention and ahead of everything
    # else, so a duration question about a first order must reach it rather than
    # any of the broad customer rules further down the catalog.
    backend = OfflineBackend()
    for question in (
        "How long does it take a new customer to place their first order?",
        "What is the average time from signup to first order?",
        "Show the activation rate by signup month.",
    ):
        assert backend.matching_rule_indexes(question)[0:1] == [1], question
        assert "avg_days_to_first_order" in backend.to_sql(question, schema="")

    # And it must not capture questions that merely mention signups or first
    # purchases without asking about the delay between them. The retention
    # question is the interesting one: it says "first purchase" but is answered
    # by the cohort rule, which is registered ahead of this one.
    assert backend.matching_rule_indexes(
        "How many customers are retained after their first purchase?"
    )[0] == 0
    assert not backend.matching_rule_indexes(
        "How many new customers signed up by month in 2024?"
    )[0:1] == [1]


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_time_to_first_order():
    # Four properties, checked against the raw tables rather than the SQL text.
    #
    # First, the grid covers every signup month exactly once, in chronological
    # order, and the per-month signup counts sum to the whole customer base --
    # the LEFT JOIN must not have dropped a customer who never ordered.
    #
    # Second, activated is a subset of customers and activation_pct is
    # re-derivable from the pair.
    #
    # Third -- the property that the sample-data fix in scripts/build_sample_db.py
    # exists to make true -- no average is negative. A negative figure would mean
    # a customer's first order predates their own signup, which was the case for
    # 42% of customers before orders were constrained to signed-up customers.
    #
    # Fourth, avg_days_to_first_order is NULL exactly when no one in the cohort
    # converted, because AVG skips the NULLs the LEFT JOIN produced.
    import sqlite3

    ans = generator.answer_question(
        DB, "How long does it take a new customer to place their first order?"
    )
    assert ans.result.columns == [
        "signup_month",
        "customers",
        "activated",
        "activation_pct",
        "avg_days_to_first_order",
    ]
    rows = [tuple(row) for row in ans.result.rows]
    assert rows, "the activation grid should not be empty"

    months = [row[0] for row in rows]
    assert months == sorted(months)
    assert len(months) == len(set(months))

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        total_customers = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        buyers = conn.execute(
            "SELECT COUNT(DISTINCT customer_id) FROM orders"
        ).fetchone()[0]
    finally:
        conn.close()

    assert sum(row[1] for row in rows) == total_customers
    assert sum(row[2] for row in rows) == buyers

    for month, customers, activated, pct, avg_days in rows:
        assert customers > 0, month
        assert 0 <= activated <= customers, month
        assert_rounds_to(pct, 100.0 * activated / customers, 1)
        if activated == 0:
            assert avg_days is None, month
        else:
            assert avg_days is not None, month
            assert avg_days >= 0, month


def test_acquisition_mix_routing():
    """The acquisition-mix rule owns "category ... first" and nothing else.

    Two directions matter. It has to win its own phrasings against the broad
    category rules registered behind it, and it must not reclaim theirs -- the
    word "category" alone is not an acquisition question, and the failure mode
    of a rule registered this early is that it silently swallows the questions
    of every rule below it.
    """
    backend = OfflineBackend()
    index = backend.matching_rule_indexes("Which category do customers buy from first?")[0]

    for question in (
        "Which category do customers buy from first?",
        "Which category acquires the most customers?",
        "What is the acquisition category mix?",
        "Which category do customers purchase from first?",
    ):
        assert backend.matching_rule_indexes(question)[0] == index, question

    # Every other category question in the gold set must keep its own rule. A
    # first-purchase notion is what separates them, and none of these have one.
    for question in (
        "Show revenue by category",
        "What percentage of revenue comes from each category?",
        "What share of customers bought from each category?",
        "What is the best-selling product in each category?",
        "How has revenue by category changed month over month?",
        "Show revenue by category with a total row.",
        "Show revenue by region and category.",
    ):
        assert index not in backend.matching_rule_indexes(question), question

    # And a question that pairs a duration word with "first order" is still an
    # activation question, decided by the earlier rule rather than by this one.
    assert backend.matching_rule_indexes(
        "How long does it take a new customer to place their first order?"
    )[0] < index


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_acquisition_mix():
    """Check the attribution against an independent recomputation.

    The property under test is not the shape of the output but the attribution
    rule itself: every customer who has ordered is counted exactly once, under
    the category they spent the most in on their first order. Asserting that by
    re-deriving it in Python from the raw tables -- rather than by pinning the
    numbers the SQL happens to produce today -- means the test fails if the
    window functions are wrong and survives a change to the sample data.

    The partition property is the one that would break silently: counting a
    customer once per category present in their first order would leave the
    columns looking entirely reasonable while inflating every figure, and only
    the sum gives it away.
    """
    import sqlite3
    from collections import defaultdict

    ans = generator.answer_question(DB, "Which category do customers buy from first?")
    assert ans.result.columns == ["category", "customers_acquired", "pct_of_customers"]
    rows = [tuple(row) for row in ans.result.rows]
    assert rows, "the acquisition mix should not be empty"

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        first_order = {}
        for customer_id, order_id, order_date in conn.execute(
            "SELECT customer_id, id, order_date FROM orders"
        ):
            current = first_order.get(customer_id)
            if current is None or (order_date, order_id) < current:
                first_order[customer_id] = (order_date, order_id)

        spend: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for customer_id, (_, order_id) in first_order.items():
            for category, quantity, unit_price in conn.execute(
                "SELECT p.category, oi.quantity, oi.unit_price "
                "FROM order_items oi JOIN products p ON p.id = oi.product_id "
                "WHERE oi.order_id = ?",
                (order_id,),
            ):
                spend[customer_id][category] += quantity * unit_price
    finally:
        conn.close()

    expected: dict[str, int] = defaultdict(int)
    for categories in spend.values():
        # Highest spend wins; the category name breaks ties, matching the SQL's
        # ORDER BY category_total DESC, category.
        winner = min(categories.items(), key=lambda item: (-item[1], item[0]))[0]
        expected[winner] += 1

    assert {row[0]: row[1] for row in rows} == dict(expected)

    # Every buyer is attributed, and attributed once.
    buyers = len(first_order)
    assert sum(row[1] for row in rows) == buyers

    for category, acquired, pct in rows:
        assert acquired > 0, category
        assert_rounds_to(pct, 100.0 * acquired / buyers, 1)

    # Sorted by size, then by name -- the deterministic order the gold row is
    # compared against.
    assert rows == sorted(rows, key=lambda row: (-row[1], row[0]))


def test_grouped_count_questions_do_not_fall_through_to_the_totals():
    # The failure this guards is not a crash but a plausible wrong answer: the
    # whole-table counters are registered last and phrased broadly ("how many
    # customers"), so before _UNGROUPED_ONLY a question asking for a per-group
    # breakdown reached them and was answered with a single, correctly labelled
    # number that dropped the grouping entirely.
    #
    # Region customer counts are the one grouped count the catalog implements,
    # so that phrasing must be *answered*; the rest must be declined, because
    # NoRuleMatchError sends the CLI's nearest-question suggestions back instead
    # of a total wearing a breakdown's label.
    backend = OfflineBackend()

    for question in (
        "How many customers are in each region?",
        "How many customers do we have in each region?",
        "How many customers per region?",
        "Show the number of customers by region.",
        "Which region has the most customers?",
    ):
        sql = backend.to_sql(question, schema="")
        assert "GROUP BY c.region" in sql, question
        assert sql != "SELECT COUNT(*) AS customer_count FROM customers"

    for question in (
        "How many orders were placed in each category?",
        "How many customers are in each category?",
    ):
        with pytest.raises(NoRuleMatchError):
            backend.to_sql(question, schema="")

    # The guard is a lookahead for breakdown phrasing only: the ungrouped
    # questions the counters exist for still reach them unchanged.
    assert (
        backend.to_sql("How many customers do we have?", schema="")
        == "SELECT COUNT(*) AS customer_count FROM customers"
    )
    assert (
        backend.to_sql("How many orders do we have?", schema="")
        == "SELECT COUNT(*) AS order_count FROM orders"
    )
    assert (
        backend.to_sql("How many products are in the catalog?", schema="")
        == "SELECT COUNT(*) AS product_count FROM products"
    )
    assert "total_revenue" in backend.to_sql("What is the total revenue?", schema="")

    # Groupings the catalog does implement are registered earlier, so the guard
    # on the catch-alls never gets the chance to decline them -- including the
    # phrasings that carry both a total word and a grouping ("revenue per
    # category"), which are the ones a guard applied too eagerly would break.
    assert "GROUP BY p.category" in backend.to_sql("Show revenue by category", schema="")
    assert "GROUP BY p.category" in backend.to_sql(
        "How much revenue did we make per category?", schema=""
    )


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_customer_count_by_region():
    # Counts and shares are recomputed from the customer table in Python rather
    # than checked against the rule's own SQL, so a GROUP BY on the wrong column
    # or a denominator narrowed to the grouped rows would show up here.
    import sqlite3
    from collections import Counter

    ans = generator.answer_question(DB, "How many customers are in each region?")
    assert ans.result.columns == ["region", "customer_count", "pct_of_customers"]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        regions = [row[0] for row in conn.execute("SELECT region FROM customers")]
    finally:
        conn.close()

    expected = Counter(regions)
    rows = ans.result.rows
    assert {row[0]: row[1] for row in rows} == dict(expected)

    # Every customer is counted exactly once -- the property a percent-of-total
    # is only meaningful against.
    assert sum(row[1] for row in rows) == len(regions)

    for _, count, pct in rows:
        assert_rounds_to(pct, 100.0 * count / len(regions), 1)

    # Largest region first, ties broken by name: four regions over one customer
    # table make an exact tie ordinary, and the gold row is compared row for row.
    assert rows == sorted(rows, key=lambda row: (-row[1], row[0]))


# --- Synonym vocabulary widened to close documented paraphrase gaps ---------
#
# Four rules used a narrower vocabulary than the rest of the catalog, so
# ordinary rephrasings fell through to no rule at all. Each was recorded as a
# `known_gap` in evals/paraphrases.jsonl; these tests pin the closed behaviour
# so the widening cannot silently regress, and -- more importantly -- pin the
# rules the widening must NOT start swallowing.


@pytest.mark.parametrize(
    "question",
    [
        "What is the total revenue?",
        "What are our total sales?",
        "What was our overall sales figure?",
        "How much revenue did we make?",
        "How much sales have we done?",
    ],
)
def test_total_revenue_rule_treats_sales_as_a_synonym_for_revenue(question):
    # "revenue|sales" already alternate freely elsewhere in the catalog; this
    # rule was the exception. All five phrasings collapse order_items to a
    # single unfiltered, ungrouped sum.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "SUM(oi.quantity * oi.unit_price)" in sql
    assert "GROUP BY" not in sql.upper()
    assert "WHERE" not in sql.upper()


@pytest.mark.parametrize(
    "question",
    ["What was total revenue in 2023?", "What were our total sales in 2023?"],
)
def test_widened_total_rule_still_declines_period_scoped_sales(question):
    # The widening is only safe because of the _UNSCOPED_ONLY guard in front
    # of it: this SQL sums every order item with no date filter, so answering
    # a question that names a year would return a plausible, correctly
    # labelled number for the wrong period. Adding "sales" to the vocabulary
    # must not create a second way in past that guard.
    with pytest.raises(NoRuleMatchError):
        OfflineBackend().to_sql(question, schema="")


@pytest.mark.parametrize(
    "question",
    ["What were total sales by month in 2024?", "Show total sales by category."],
)
def test_widened_total_rule_does_not_shadow_grouped_sales_questions(question):
    # _UNGROUPED_ONLY declines the same phrasing when it asks for a breakdown,
    # which lets these fall through to the rules that do group. Asserting the
    # SQL differs from the bare total is the point: a grouped question that
    # silently collapsed to one all-time figure is the failure being guarded.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "GROUP BY" in sql.upper()
    assert sql != OfflineBackend().to_sql("What is the total revenue?", schema="")


@pytest.mark.parametrize(
    "question",
    [
        "Which 5 customers spent the most?",
        "Who are our five biggest customers?",
        "Show our largest customers.",
        "Who are our top customers?",
        "List the 10 biggest customers.",
    ],
)
def test_top_spenders_rule_accepts_size_superlatives(question):
    # This schema has no size attribute for a customer, so "biggest"/"largest"
    # can only mean spend. The count is optional because the SQL always
    # returns five rows -- including for "the 10 biggest customers", which is
    # answered with a five-row leaderboard rather than declined.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "ORDER BY total_spent DESC" in sql
    assert "LIMIT 5" in sql


def test_concentration_question_outranks_the_widened_top_spenders_rule():
    # The interesting interaction in this change. "How concentrated is revenue
    # among our biggest customers?" now matches *both* rules: the Pareto rule
    # on "concentrated", and the top-spenders rule on "biggest customers".
    # First-match resolution decides, and the Pareto rule is registered first
    # -- without that ordering this question would return a plain top-5 list
    # and answer something the user did not ask.
    concentration = OfflineBackend().to_sql(
        "How concentrated is revenue among our biggest customers?", schema=""
    )
    top_spenders = OfflineBackend().to_sql(
        "Who are our five biggest customers?", schema=""
    )
    assert "NTILE(5)" in concentration
    assert "NTILE" not in top_spenders
    assert concentration != top_spenders


def test_concentration_adjective_and_noun_reach_the_same_rule():
    # The predicative phrasing puts the adjective before its subject, which
    # neither noun alternative could reach; both word orders are spelled out.
    noun = OfflineBackend().to_sql("Show revenue concentration.", schema="")
    adjective = OfflineBackend().to_sql("How concentrated is revenue?", schema="")
    assert noun == adjective


@pytest.mark.parametrize(
    "question",
    ["Show revenue by region", "Break down revenue per region", "Sales per region."],
)
def test_revenue_by_region_accepts_the_same_connectors_as_its_sibling(question):
    # The category rule always allowed "by" or "per"; the region rule allowed
    # only "by". The two were inconsistent for no reason but the order they
    # were written in.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "GROUP BY c.region" in sql


def test_region_rule_stays_pinned_to_the_literal_region_column():
    # "Show revenue by salesperson" is a precision-guard question precisely
    # because it borrows this rule's vocabulary for a column the schema does
    # not have. Widening the connector must not widen the dimension.
    with pytest.raises(NoRuleMatchError):
        OfflineBackend().to_sql("Show revenue by salesperson.", schema="")
    with pytest.raises(NoRuleMatchError):
        OfflineBackend().to_sql("Break down revenue per salesperson.", schema="")


@pytest.mark.parametrize(
    "question",
    [
        "How many products are in each category?",
        "Show the number of products per category.",
        "Products by category",
        "What is the product count by category?",
        "Which category has the most products?",
    ],
)
def test_offline_matches_products_per_category_phrasings(question):
    sql = OfflineBackend().to_sql(question, schema="")
    assert "GROUP BY p.category" in sql
    assert "product_count" in sql


def test_products_per_category_leaves_the_whole_catalog_count_alone():
    # The grouped rule sits ahead of the catalog-wide count. The ungrouped
    # phrasings must still reach the single-number rule, or "how many products
    # do we have?" would come back as four rows.
    backend = OfflineBackend()
    for question in (
        "How many products are in the catalog?",
        "How many products do we have?",
    ):
        assert backend.to_sql(question, schema="") == (
            "SELECT COUNT(*) AS product_count FROM products"
        )


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_products_per_category():
    # Cross-check against a direct recomputation in Python rather than SQL, so
    # the assertion does not restate the rule's own GROUP BY.
    import sqlite3

    ans = generator.answer_question(DB, "How many products are in each category?")
    assert ans.result.columns == [
        "category",
        "product_count",
        "avg_price",
        "min_price",
        "max_price",
    ]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        catalog = conn.execute("SELECT category, price FROM products").fetchall()
    finally:
        conn.close()

    prices: dict[str, list[float]] = {}
    for category, price in catalog:
        prices.setdefault(category, []).append(price)

    expected = sorted(
        (
            (cat, len(vals), round(sum(vals) / len(vals), 2), min(vals), max(vals))
            for cat, vals in prices.items()
        ),
        key=lambda row: (-row[1], row[0]),
    )
    assert [tuple(row) for row in ans.result.rows] == expected
    # Every product is counted exactly once: the groups partition the catalog.
    assert sum(row[1] for row in ans.result.rows) == len(catalog)


@pytest.mark.parametrize(
    "question",
    [
        "How many different categories does each customer buy from?",
        "How many categories do customers buy from?",
        "Show categories per customer.",
        "What is the category breadth of our customers?",
        "What is the number of distinct categories per customer?",
    ],
)
def test_offline_matches_category_breadth_phrasings(question):
    sql = OfflineBackend().to_sql(question, schema="")
    assert "categories_bought" in sql, question


def test_category_breadth_does_not_shadow_category_penetration():
    # Both rules speak of customers and categories; the penetration questions
    # must keep their per-category answer.
    backend = OfflineBackend()
    for question in (
        "How many customers bought from each category?",
        "What share of customers bought from each category?",
    ):
        assert "penetration_pct" in backend.to_sql(question, schema=""), question


def test_category_breadth_distribution_is_consistent_with_the_data():
    # The distribution must account for every buyer exactly once, the shares
    # must total 100, and the breadth must never exceed the category count.
    import sqlite3

    sql = OfflineBackend().to_sql(
        "How many different categories does each customer buy from?", schema=""
    )
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        rows = conn.execute(sql).fetchall()
        buyers = conn.execute("SELECT COUNT(DISTINCT customer_id) FROM orders").fetchone()[0]
        categories = conn.execute("SELECT COUNT(DISTINCT category) FROM products").fetchone()[0]
    finally:
        conn.close()
    assert sum(r[1] for r in rows) == buyers
    assert sum(r[2] for r in rows) == pytest.approx(100.0, abs=0.2)
    assert [r[0] for r in rows] == sorted({r[0] for r in rows})
    assert all(1 <= r[0] <= categories for r in rows)


@pytest.mark.parametrize(
    "question",
    [
        "Show revenue by customer signup quarter.",
        "Show sales by signup quarter.",
        "Break down revenue by quarter of sign-up.",
    ],
)
def test_offline_matches_revenue_by_signup_quarter_phrasings(question):
    # Acquisition view: group by when the customer joined, not when they ordered.
    sql = OfflineBackend().to_sql(question, schema="")
    assert "c.signup_date" in sql
    assert "LEFT JOIN orders" in sql


def test_revenue_by_signup_quarter_does_not_shadow_order_date_quarters():
    # "revenue by quarter" has no signup word and must keep bucketing by
    # order_date, which is a different question with different numbers.
    plain = OfflineBackend().to_sql("Show revenue by quarter in 2024.", schema="")
    assert "signup_date" not in plain
    assert "o.order_date" in plain


def test_revenue_by_signup_quarter_keeps_customers_who_never_ordered():
    # Run the rule's SQL on a tiny in-memory DB: a signup who never ordered must
    # still count toward `customers` (an inner join would drop them).
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, region TEXT, signup_date TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT);
        CREATE TABLE order_items (id INTEGER PRIMARY KEY, order_id INTEGER, product_id INTEGER,
                                  quantity INTEGER, unit_price REAL);
        INSERT INTO customers VALUES (1,'a','East','2023-02-01'),(2,'b','East','2023-03-15'),
                                     (3,'c','West','2023-05-01');
        INSERT INTO orders VALUES (1, 1, '2024-01-05');
        INSERT INTO order_items VALUES (1, 1, 1, 2, 10.0), (2, 1, 2, 1, 5.0);
        """
    )
    sql = OfflineBackend().to_sql("Show revenue by customer signup quarter.", schema="")
    rows = conn.execute(sql).fetchall()
    assert rows == [("2023-Q1", 2, 25.0, 12.5), ("2023-Q2", 1, 0.0, 0.0)]


@pytest.mark.parametrize(
    "question",
    [
        "How many orders were placed in each region?",
        "How many orders did each region place?",
        "Show the number of orders by region.",
        "Orders per region",
        "Which region has the most orders?",
    ],
)
def test_offline_matches_order_count_by_region_phrasings(question):
    sql = OfflineBackend().to_sql(question, schema="")
    assert "GROUP BY c.region" in sql
    # COUNT(*) over orders joined only to customers: joining order_items would
    # repeat each order once per line item.
    assert "order_items" not in sql


def test_order_count_by_region_leaves_neighbouring_rules_alone():
    backend = OfflineBackend()
    assert "GROUP BY c.region" in backend.to_sql("Show revenue by region", schema="")
    assert "total_revenue" not in backend.to_sql("Orders per region", schema="")
    assert (
        backend.to_sql("How many orders do we have?", schema="")
        == "SELECT COUNT(*) AS order_count FROM orders"
    )


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_order_count_by_region():
    # Recomputed in Python from the raw tables, not from the rule's own SQL.
    import sqlite3
    from collections import Counter

    ans = generator.answer_question(DB, "How many orders were placed in each region?")
    assert ans.result.columns == ["region", "order_count", "pct_of_orders"]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        regions = dict(conn.execute("SELECT id, region FROM customers"))
        order_customers = [r[0] for r in conn.execute("SELECT customer_id FROM orders")]
    finally:
        conn.close()

    expected = Counter(regions[c] for c in order_customers)
    rows = ans.result.rows
    assert {r[0]: r[1] for r in rows} == dict(expected)
    assert sum(r[1] for r in rows) == len(order_customers)
    assert sum(r[2] for r in rows) == pytest.approx(100.0, abs=0.2)
    counts = [r[1] for r in rows]
    assert counts == sorted(counts, reverse=True)


@pytest.mark.parametrize(
    "question",
    [
        "What is the average revenue per customer in each region?",
        "Show ARPU by region.",
        "Which region has the highest spend per customer?",
        "Revenue per customer by region",
    ],
)
def test_offline_matches_arpu_by_region_phrasings(question):
    sql = OfflineBackend().to_sql(question, schema="")
    assert "GROUP BY c.region" in sql
    assert "avg_revenue_per_customer" in sql


def test_arpu_by_region_leaves_neighbouring_rules_alone():
    backend = OfflineBackend()
    # The ungrouped ARPU question still gets the single global figure.
    assert "GROUP BY c.region" not in backend.to_sql(
        "What is the average revenue per customer?", schema=""
    )
    # Per-region questions about other measures keep their own rules.
    assert "paying_customers" not in backend.to_sql("Show revenue by region", schema="")
    assert "customer_spend" in backend.to_sql(
        "Who is the top-spending customer in each region?", schema=""
    )


def test_arpu_by_region_averages_per_customer_not_per_order_line():
    # One region, two paying customers: A has two order lines (10 + 20), B has
    # one (30). Per-customer totals are 30 and 30, so ARPU is 30.0; averaging
    # the three raw lines would give 20.0. A customer who never ordered must
    # not dilute the denominator.
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE customers (id INTEGER, name TEXT, region TEXT, signup_date TEXT);
        CREATE TABLE orders (id INTEGER, customer_id INTEGER, order_date TEXT);
        CREATE TABLE order_items (
            id INTEGER, order_id INTEGER, product_id INTEGER,
            quantity INTEGER, unit_price REAL
        );
        INSERT INTO customers VALUES
            (1, 'A', 'North', '2024-01-01'),
            (2, 'B', 'North', '2024-01-01'),
            (3, 'C', 'North', '2024-01-01');
        INSERT INTO orders VALUES (1, 1, '2024-02-01'), (2, 2, '2024-02-02');
        INSERT INTO order_items VALUES
            (1, 1, 1, 1, 10.0), (2, 1, 2, 1, 20.0), (3, 2, 1, 1, 30.0);
        """
    )
    sql = OfflineBackend().to_sql("Show ARPU by region.", schema="")
    assert conn.execute(sql).fetchall() == [("North", 2, 60.0, 30.0)]


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_arpu_by_region():
    # Recomputed in Python from the raw tables, not from the rule's own SQL.
    import sqlite3
    from collections import defaultdict

    ans = generator.answer_question(DB, "What is the average revenue per customer in each region?")
    assert ans.result.columns == [
        "region",
        "paying_customers",
        "total_revenue",
        "avg_revenue_per_customer",
    ]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        regions = dict(conn.execute("SELECT id, region FROM customers"))
        spend: dict[int, float] = defaultdict(float)
        for customer_id, qty, price in conn.execute(
            "SELECT o.customer_id, oi.quantity, oi.unit_price "
            "FROM orders o JOIN order_items oi ON oi.order_id = o.id"
        ):
            spend[customer_id] += qty * price
    finally:
        conn.close()

    by_region: dict[str, list[float]] = defaultdict(list)
    for customer_id, total in spend.items():
        by_region[regions[customer_id]].append(total)

    rows = ans.result.rows
    assert {r[0] for r in rows} == set(by_region)
    for region, buyers, revenue, avg in rows:
        totals = by_region[region]
        assert buyers == len(totals)
        assert revenue == pytest.approx(sum(totals), abs=0.01)
        assert avg == pytest.approx(sum(totals) / len(totals), abs=0.01)
    avgs = [r[3] for r in rows]
    assert avgs == sorted(avgs, reverse=True)


@pytest.mark.parametrize(
    "question",
    [
        "Which products are priced above the average for their category?",
        "Which products cost more than their category's average price?",
        "List products with a price above their category average.",
        "Show products that are more expensive than the average in their category",
    ],
)
def test_offline_matches_products_above_category_average_phrasings(question):
    sql = OfflineBackend().to_sql(question, schema="")
    assert "category_avg_price" in sql
    assert "premium" in sql


def test_products_above_category_average_leaves_neighbouring_rules_alone():
    backend = OfflineBackend()
    # The revenue-based "above-average categories" question keeps its own rule.
    assert "category_revenue" in backend.to_sql(
        "Which categories have above-average revenue?", schema=""
    )
    # Plain product-revenue and category questions are untouched.
    assert "premium" not in backend.to_sql("Show revenue by category", schema="")
    assert "premium" not in backend.to_sql(
        "What are the top 5 products by revenue?", schema=""
    )


def test_products_above_category_average_uses_each_categorys_own_mean():
    # Category X: prices 10, 20, 90 (mean 40) -> only the 90 item qualifies.
    # Category Y: prices 100, 110 (mean 105) -> only the 110 item qualifies.
    # A single global mean (66.0) would wrongly return 90, 100 and 110, and
    # would miss nothing in Y but add Y's 100; this data separates the two.
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE products (
            id INTEGER, name TEXT, category TEXT, price REAL
        );
        INSERT INTO products VALUES
            (1, 'x10', 'X', 10.0), (2, 'x20', 'X', 20.0), (3, 'x90', 'X', 90.0),
            (4, 'y100', 'Y', 100.0), (5, 'y110', 'Y', 110.0);
        """
    )
    sql = OfflineBackend().to_sql(
        "Which products are priced above the average for their category?", schema=""
    )
    assert conn.execute(sql).fetchall() == [
        ("X", "x90", 90.0, 40.0, 50.0),
        ("Y", "y110", 110.0, 105.0, 5.0),
    ]


def test_products_above_category_average_excludes_ties_and_single_product_categories():
    # A product equal to its category mean is not "above" it, and a category
    # with one product has itself as the mean, so it never qualifies.
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE products (id INTEGER, name TEXT, category TEXT, price REAL);
        INSERT INTO products VALUES
            (1, 'a', 'X', 10.0), (2, 'b', 'X', 10.0), (3, 'solo', 'Z', 50.0);
        """
    )
    sql = OfflineBackend().to_sql(
        "Which products cost more than their category average price?", schema=""
    )
    assert conn.execute(sql).fetchall() == []


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_products_above_category_average():
    # Recomputed in Python from the raw products table, not from the rule's SQL.
    import sqlite3
    from collections import defaultdict

    ans = generator.answer_question(
        DB, "Which products are priced above the average for their category?"
    )
    assert ans.result.columns == [
        "category",
        "name",
        "price",
        "category_avg_price",
        "premium",
    ]

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        products = conn.execute("SELECT category, name, price FROM products").fetchall()
    finally:
        conn.close()

    prices: dict[str, list[float]] = defaultdict(list)
    for category, _, price in products:
        prices[category].append(price)
    mean = {c: sum(v) / len(v) for c, v in prices.items()}
    expected = {name for category, name, price in products if price > mean[category]}

    rows = ans.result.rows
    assert {r[1] for r in rows} == expected
    assert expected  # the sample data must exercise the rule
    for category, _, price, avg, premium in rows:
        assert avg == pytest.approx(mean[category], abs=0.005)
        assert premium == pytest.approx(price - mean[category], abs=0.005)


@pytest.mark.parametrize(
    "question",
    [
        "Show the distribution of order values.",
        "What is the order value distribution?",
        "Show a histogram of order totals.",
        "How are order values distributed?",
        "Break down orders by value band.",
    ],
)
def test_offline_matches_order_value_distribution_phrasings(question):
    sql = OfflineBackend().to_sql(question, schema="")
    assert "order_value_band" in sql
    assert "WITH order_totals" in sql


def test_order_value_distribution_does_not_shadow_neighbouring_rules():
    # The band vocabulary must not capture the scalar order-value rules or the
    # orders-per-customer distribution, which share the words "order" and
    # "distribution" but answer different questions.
    backend = OfflineBackend()
    for question in (
        "What is the average order value?",
        "What is the median order value?",
        "Show the distribution of orders per customer.",
        "What are the 10 largest orders?",
        "Show revenue by price tier.",
    ):
        assert "order_value_band" not in backend.to_sql(question, schema=""), question
    assert len(backend.matching_rule_indexes("Show the distribution of order values.")) == 1


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_order_value_distribution():
    # Independent Python recomputation from raw item rows: total each order,
    # bucket it, and the query must agree band for band. Every order lands in
    # exactly one band, so counts sum to the order total, percentages to ~100
    # and band revenue to total revenue; bands come back cheapest-first.
    import sqlite3
    from collections import defaultdict

    ans = generator.answer_question(DB, "Show the distribution of order values.")
    assert ans.result.columns == ["order_value_band", "orders", "pct_of_orders", "revenue"]
    rows = [tuple(row) for row in ans.result.rows]
    assert [r[0] for r in rows] == [
        "Under $50", "$50-$99.99", "$100-$199.99", "$200-$399.99", "$400 and up",
    ]

    def band(total: float) -> str:
        for limit, label in ((50, "Under $50"), (100, "$50-$99.99"),
                             (200, "$100-$199.99"), (400, "$200-$399.99")):
            if total < limit:
                return label
        return "$400 and up"

    conn = sqlite3.connect(DB)
    try:
        totals = [t for (t,) in conn.execute(
            "SELECT SUM(quantity * unit_price) FROM order_items GROUP BY order_id")]
    finally:
        conn.close()
    counts: dict[str, int] = defaultdict(int)
    revenue: dict[str, float] = defaultdict(float)
    for t in totals:
        counts[band(t)] += 1
        revenue[band(t)] += t
    for label, n, pct, rev in rows:
        assert n == counts[label]
        assert pct == pytest.approx(100.0 * n / len(totals), abs=0.05)
        assert rev == pytest.approx(revenue[label], abs=0.01)
    assert sum(r[1] for r in rows) == len(totals)


@pytest.mark.parametrize(
    "question",
    [
        "How many units were sold in each category?",
        "Show units sold by category.",
        "Quantity ordered per category.",
        "Items sold across categories.",
    ],
)
def test_offline_matches_units_sold_by_category_phrasings(question):
    sql = OfflineBackend().to_sql(question, schema="")
    assert "units_sold" in sql
    assert "pct_of_units" in sql


def test_units_sold_by_category_does_not_shadow_neighbouring_rules():
    # Revenue and best-seller questions share the word "category" but are
    # measured in dollars or ranked by product, not totalled in units.
    backend = OfflineBackend()
    for question in (
        "Show revenue by category",
        "What is the best-selling product in each category?",
        "What is the average number of items per order?",
    ):
        assert "pct_of_units" not in backend.to_sql(question, schema="")


def test_end_to_end_units_sold_by_category():
    import sqlite3

    # Independent recomputation in Python from the raw tables.
    sql = OfflineBackend().to_sql("How many units were sold in each category?", schema="")
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        rows = conn.execute(sql).fetchall()
        expected: dict[str, int] = {}
        for category, quantity in conn.execute(
            "SELECT p.category, oi.quantity FROM order_items oi "
            "JOIN products p ON p.id = oi.product_id"
        ):
            expected[category] = expected.get(category, 0) + quantity
    finally:
        conn.close()
    assert {r[0]: r[1] for r in rows} == expected
    assert sum(r[3] for r in rows) == pytest.approx(100.0, abs=0.2)
    units = [r[1] for r in rows]
    assert units == sorted(units, reverse=True)


@pytest.mark.parametrize(
    "question",
    [
        "Which day had the most orders?",
        "What were our busiest days?",
        "Show the peak day for orders.",
        "On which dates did we get the most orders in a single day?",
    ],
)
def test_offline_matches_busiest_days_phrasings(question):
    sql = OfflineBackend().to_sql(question, schema="")
    assert "busiest_rank" in sql


def test_busiest_days_declines_weekday_and_period_scoped_questions():
    # "Day of the week" is a different question (a weekday rollup) and a year
    # scope is a window this all-time SQL does not honour; answering either
    # with the top-ten dates would look right and be wrong.
    backend = OfflineBackend()
    for question in (
        "Which day of the week has the most orders?",
        "What was the busiest day in 2024?",
        "Which day last month had the most orders?",
    ):
        if backend.matching_rule_indexes(question):
            assert "busiest_rank" not in backend.to_sql(question, schema="")


def test_busiest_days_does_not_shadow_neighbouring_rules():
    backend = OfflineBackend()
    for question in (
        "Show revenue by day of week.",
        "What are the 10 largest orders?",
        "Which month had the highest revenue?",
    ):
        assert "busiest_rank" not in backend.to_sql(question, schema="")


def test_end_to_end_busiest_days():
    import sqlite3

    sql = OfflineBackend().to_sql("Which day had the most orders?", schema="")
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        rows = conn.execute(sql).fetchall()
        per_day: dict[str, int] = {}
        for (order_date,) in conn.execute(
            "SELECT order_date FROM orders WHERE id IN (SELECT order_id FROM order_items)"
        ):
            per_day[order_date] = per_day.get(order_date, 0) + 1
    finally:
        conn.close()
    assert len(rows) == 10
    counts = sorted(per_day.values(), reverse=True)
    assert [r[1] for r in rows] == counts[:10]
    assert all(per_day[r[0]] == r[1] for r in rows)
    # RANK: tied days share a rank, and a rank is 1 + days strictly ahead.
    for _, orders, _, rank in rows:
        assert rank == 1 + sum(1 for n in per_day.values() if n > orders)


@pytest.mark.parametrize(
    "question",
    [
        "How many orders were placed each month?",
        "Show the number of orders per month.",
        "Orders each month.",
        "What was our monthly order volume?",
    ],
)
def test_offline_matches_orders_by_month_phrasings(question):
    sql = OfflineBackend().to_sql(question, schema="")
    assert "strftime('%Y-%m', order_date) AS month" in sql
    assert "COUNT(*) AS orders" in sql


def test_orders_by_month_declines_period_scoped_questions():
    # A year or relative window is one this all-time SQL does not honour;
    # answering with every month on record would look right and be wrong.
    backend = OfflineBackend()
    for question in (
        "How many orders were placed each month in 2024?",
        "Show orders per month over the last 6 months.",
    ):
        assert backend.matching_rule_indexes(question) == []


def test_orders_by_month_does_not_shadow_neighbouring_rules():
    backend = OfflineBackend()
    for question in (
        "Show total sales by month in 2024",
        "How many orders were placed in the last 30 days?",
        "How many unique customers placed an order each month in 2024?",
        "How many orders do we have?",
    ):
        assert "COUNT(*) AS orders" not in backend.to_sql(question, schema="") or (
            "strftime('%Y-%m', order_date) AS month" not in backend.to_sql(question, schema="")
        )


def test_end_to_end_orders_by_month():
    import sqlite3

    sql = OfflineBackend().to_sql("How many orders were placed each month?", schema="")
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        rows = conn.execute(sql).fetchall()
        per_month: dict[str, int] = {}
        for (order_date,) in conn.execute(
            "SELECT order_date FROM orders WHERE id IN (SELECT order_id FROM order_items)"
        ):
            per_month[order_date[:7]] = per_month.get(order_date[:7], 0) + 1
        total_revenue = conn.execute(
            "SELECT ROUND(SUM(quantity * unit_price), 2) FROM order_items"
        ).fetchone()[0]
    finally:
        conn.close()
    # One row per month, in calendar order, each count equal to a Python tally.
    assert [r[0] for r in rows] == sorted(per_month)
    assert {r[0]: r[1] for r in rows} == per_month
    # Counting orders, not line items: the counts sum to the order total.
    assert sum(r[1] for r in rows) == sum(per_month.values())
    assert sum(r[2] for r in rows) == pytest.approx(total_revenue, abs=0.05)


@pytest.mark.parametrize(
    "question",
    [
        "Which customers placed the most orders?",
        "Who are our most frequent customers?",
        "Show the top customers by number of orders.",
        "Which customers buy most often?",
        "Top 10 customers by order count",
    ],
)
def test_offline_matches_most_frequent_customers_phrasings(question):
    sql = OfflineBackend().to_sql(question, schema="")
    assert "RANK() OVER (ORDER BY orders DESC) AS order_rank" in sql
    assert "r.order_rank <= 10" in sql


def test_order_count_leaderboard_is_not_answered_by_spend_leaderboard():
    # Regression: "top customers by number of orders" used to reach the spend
    # leaderboard through its "top ... customers" alternative, returning a
    # ranking by dollars under a label that asked for a ranking by orders.
    sql = OfflineBackend().to_sql("Show the top customers by number of orders.", schema="")
    assert "total_spent" not in sql


def test_most_frequent_customers_declines_other_questions():
    backend = OfflineBackend()
    for question in (
        "Which customers placed the fewest orders?",  # ascending: SQL ranks the top
        "Which customers placed the most orders in 2024?",  # no date filter
        "Which customers placed the most orders last month?",
        "Which customer placed the most orders in each region?",  # per-group
    ):
        assert backend.matching_rule_indexes(question) == []


def test_most_frequent_customers_does_not_take_neighbouring_questions():
    backend = OfflineBackend()
    frequent_sql = backend.to_sql("Which customers placed the most orders?", schema="")
    for question in (
        "Which 5 customers spent the most?",
        "Who are our top customers?",
        "Show the distribution of orders per customer.",
        "Which day had the most orders?",
        "How many orders do we have?",
    ):
        assert backend.to_sql(question, schema="") != frequent_sql


def test_end_to_end_most_frequent_customers_keeps_ties_at_the_cutoff():
    # Checked against counts computed in Python, not against another query:
    # every customer whose order count is at least the tenth-highest count is
    # returned (ties included), and nobody below it is.
    db_path = os.path.join(os.path.dirname(__file__), "..", "data", "store.db")
    if not os.path.exists(db_path):
        pytest.skip("sample DB not built; run scripts/build_sample_db.py")
    import sqlite3
    from collections import Counter

    sql = OfflineBackend().to_sql("Which customers placed the most orders?", schema="")
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(sql).fetchall()
        # One (customer, order) pair per order that has items, tallied here.
        pairs = conn.execute(
            "SELECT DISTINCT o.customer_id, o.id FROM orders o "
            "JOIN order_items oi ON oi.order_id = o.id"
        ).fetchall()
    per_customer = Counter(customer_id for customer_id, _ in pairs)

    tenth_highest = sorted(per_customer.values(), reverse=True)[9]
    expected = {cid for cid, n in per_customer.items() if n >= tenth_highest}
    assert {row[0] for row in rows} == expected
    assert len(rows) >= 10
    for customer_id, _, _, orders, _, rank in rows:
        assert orders == per_customer[customer_id]
        assert rank == 1 + sum(1 for n in per_customer.values() if n > orders)
    assert [row[5] for row in rows] == sorted(row[5] for row in rows)


# --- Inverted word order for the median and basket-size rules --------------
#
# Both phrasings below were documented `known_gap`s in evals/paraphrases.jsonl:
# the rules required the metric noun directly after the statistic ("median
# order value", "items per order"). The tests pin the widened routing and,
# just as importantly, the near-miss phrasings it must keep declining.


@pytest.mark.parametrize(
    "question",
    [
        "What's the median value of an order?",
        "What is the median total of each order?",
        "What is the median amount of an order?",
    ],
)
def test_median_rule_accepts_inverted_value_of_an_order(question):
    sql = OfflineBackend().to_sql(question, schema="")
    assert sql == OfflineBackend().to_sql("What is the median order value?", schema="")


@pytest.mark.parametrize(
    "question",
    [
        "How many items are in an average order?",
        "How many units are in a typical order?",
        "How many items in the average order?",
    ],
)
def test_basket_size_rule_accepts_items_in_an_average_order(question):
    sql = OfflineBackend().to_sql(question, schema="")
    assert sql == OfflineBackend().to_sql(
        "What is the average number of items per order?", schema=""
    )


@pytest.mark.parametrize(
    "question",
    [
        # One specific order, not a mean across orders.
        "How many items are in order 42?",
        # "size" is units, not money: must not reach the median-value rule.
        "What is the median size of an order?",
        # Both rules are all-time; a named period must still be declined by
        # the _UNSCOPED_ONLY guard rather than answered with the wrong window.
        "What's the median value of an order in 2023?",
        "How many items are in an average order this year?",
    ],
)
def test_inverted_phrasings_do_not_over_reach(question):
    with pytest.raises(NoRuleMatchError):
        OfflineBackend().to_sql(question, schema="")


# --- Both word orders for monthly sales in the pinned year -----------------
#
# "Break the 2024 total sales down by month." was a documented `known_gap` in
# evals/paraphrases.jsonl: the rule wanted the literal phrase "total sales by
# month" with the year after it. These tests pin the widened routing and the
# near-miss phrasings it must keep declining.

_MONTHLY_SALES_QUESTION = "What were total sales by month in 2024?"


@pytest.mark.parametrize(
    "question",
    [
        "Break the 2024 total sales down by month.",
        "Break total sales down by month for 2024.",
        # The year ahead of the phrase, which the old pattern also missed.
        "In 2024, what were total sales by month?",
    ],
)
def test_monthly_sales_rule_accepts_either_word_order(question):
    backend = OfflineBackend()
    assert backend.to_sql(question, schema="") == backend.to_sql(
        _MONTHLY_SALES_QUESTION, schema=""
    )


@pytest.mark.parametrize(
    "question",
    [
        # "down" as a direction, not a breakdown: a yes/no question about a
        # decline, which a monthly series does not answer.
        "Are total sales down by month in 2024?",
        # The SQL is pinned to 2024, so another year, or no year at all, must
        # be declined and not answered with the 2024 series.
        "Break the 2023 total sales down by month.",
        "Break total sales down by month.",
        "Break the 2024 total sales down by month versus 2023.",
    ],
)
def test_monthly_sales_rule_does_not_over_reach(question):
    with pytest.raises(NoRuleMatchError):
        OfflineBackend().to_sql(question, schema="")


# --- Above-average spenders -------------------------------------------------
#
# "Which customers spent more than the average customer?" used to reach the
# top-5 leaderboard through its ``customers ... spent`` alternative and come
# back as five rows. These tests pin the new rule's routing, the neighbouring
# questions it must decline, and the leaderboard's refusal of comparisons.

_ABOVE_AVERAGE_QUESTION = "Which customers spent more than the average customer?"
_TOP_CUSTOMERS_QUESTION = "Which 5 customers spent the most?"


@pytest.mark.parametrize(
    "question",
    [
        "Which customers have above-average spend?",
        "List the customers whose total spending exceeds the average.",
        "Show customers who spend more than average.",
        "Who are our above-average spenders?",
        "Which customers have higher than average revenue?",
        # "per customer" is a grouping phrase to _UNGROUPED_ONLY, which is why
        # this rule does not carry that guard.
        "Which customers spend more than the average spend per customer?",
    ],
)
def test_above_average_spenders_phrasings_route_to_the_rule(question):
    backend = OfflineBackend()
    assert backend.to_sql(question, schema="") == backend.to_sql(
        _ABOVE_AVERAGE_QUESTION, schema=""
    )


def test_above_average_spenders_is_not_the_leaderboard():
    backend = OfflineBackend()
    above_average = backend.to_sql(_ABOVE_AVERAGE_QUESTION, schema="")
    leaderboard = backend.to_sql(_TOP_CUSTOMERS_QUESTION, schema="")
    assert above_average != leaderboard
    assert "LIMIT" not in above_average
    assert "LIMIT 5" in leaderboard


@pytest.mark.parametrize(
    "question",
    [
        # The other side of the mean: there is no below-average rule.
        "Which customers spent less than the average customer?",
        "Which customers spent below average?",
        # A count or a share, not the list this SQL returns.
        "How many customers spent more than the average?",
        "What percentage of customers spent more than average?",
        # An average within a group, or per order, is a different threshold.
        "Which customers spent more than the average for their region?",
        "Which customers spent more than the average order value?",
        # The SQL is all-time, so a period must be declined, not dropped.
        "Which customers spent more than average in 2024?",
        # Negation flips the filter.
        "Which customers didn't spend more than the average?",
        # A fixed-amount threshold, which no rule implements.
        "Which customers spent over $1000?",
    ],
)
def test_spend_comparisons_the_catalog_cannot_answer_are_declined(question):
    with pytest.raises(NoRuleMatchError):
        OfflineBackend().to_sql(question, schema="")


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_end_to_end_above_average_spenders():
    import sqlite3

    ans = generator.answer_question(DB, _ABOVE_AVERAGE_QUESTION)
    assert ans.result.columns == [
        "customer_id",
        "customer",
        "region",
        "total_spent",
        "above_average_by",
    ]

    # Recompute the answer from per-customer totals, taking the mean in Python
    # so the threshold is not derived by the query under test.
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        spend_by_customer = dict(
            conn.execute(
                """
                SELECT o.customer_id, ROUND(SUM(oi.quantity * oi.unit_price), 2)
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.customer_id
                """
            ).fetchall()
        )
    finally:
        conn.close()
    mean_spend = sum(spend_by_customer.values()) / len(spend_by_customer)
    expected_ids = {cid for cid, spend in spend_by_customer.items() if spend > mean_spend}

    returned_ids = [row[0] for row in ans.result.rows]
    assert len(returned_ids) == len(set(returned_ids))  # one row per customer
    assert set(returned_ids) == expected_ids
    # A filter, not a leaderboard: some customers qualify and some do not.
    assert 5 < len(expected_ids) < len(spend_by_customer)

    spends = [row[3] for row in ans.result.rows]
    assert spends == sorted(spends, reverse=True)
    for customer_id, _name, _region, total_spent, margin in ans.result.rows:
        assert total_spent == spend_by_customer[customer_id]
        assert margin > 0
        assert_rounds_to(margin, total_spent - mean_spend, 2)


@pytest.mark.skipif(not os.path.exists(DB), reason="sample DB not built")
def test_above_average_threshold_is_the_arpu_figure():
    # Both rules average spend over paying customers only, so the bar a
    # customer has to clear here is the number the ARPU rule reports.
    above = generator.answer_question(DB, _ABOVE_AVERAGE_QUESTION)
    arpu = generator.answer_question(DB, "What is the average revenue per customer?")
    arpu_figure = dict(zip(arpu.result.columns, arpu.result.rows[0], strict=True))[
        "avg_revenue_per_customer"
    ]
    _id, _name, _region, total_spent, margin = above.result.rows[0]
    # Each side is rounded to cents independently, so allow two cents.
    assert abs((total_spent - margin) - arpu_figure) <= 0.02


# --------------------------------------------------------------------------- #
# ARPU: the ungrouped rule declines breakdowns and periods it cannot compute
# --------------------------------------------------------------------------- #
# The ungrouped ARPU rule returns one all-time, all-customer figure. It could
# not carry _UNGROUPED_ONLY, because that guard reads "per customer" as a
# breakdown, so "average revenue per customer by category" used to come back
# as that single figure. These tests pin the narrower guard from both sides.

_ARPU_QUESTION = "What is the average revenue per customer?"
_ARPU_BY_REGION_QUESTION = "What is the average revenue per customer in each region?"


@pytest.mark.parametrize(
    "question",
    [
        "What is the mean revenue per customer?",
        "What is our ARPU?",
        "Show per-customer revenue.",
        "What is the average spend per customer?",
    ],
)
def test_arpu_keeps_its_own_per_customer_phrasings(question):
    backend = OfflineBackend()
    assert backend.to_sql(question, schema="") == backend.to_sql(
        _ARPU_QUESTION, schema=""
    )


def test_arpu_by_region_still_routes_to_the_grouped_rule():
    backend = OfflineBackend()
    by_region = backend.to_sql(_ARPU_BY_REGION_QUESTION, schema="")
    assert "GROUP BY c.region" in by_region
    # The ungrouped rule no longer matches this question at all, so the
    # routing no longer depends on which of the two is registered first.
    assert backend.to_sql("Show ARPU by region.", schema="") == by_region


@pytest.mark.parametrize(
    "question",
    [
        # Groupings no rule computes ARPU for.
        "What is the average revenue per customer by category?",
        "What is the revenue per customer in each category?",
        "Show average revenue per customer for each month.",
        "Average spend per customer by quarter",
        # Periods the SQL has no date filter for.
        "What is the average revenue per customer in 2023?",
        "Average revenue per customer over the last 90 days",
    ],
)
def test_arpu_questions_the_sql_cannot_answer_decline(question):
    # Declining matters on both sides of the fix: before it these reached the
    # ungrouped ARPU rule, and with only the ARPU guard the category ones fell
    # through to revenue-by-category, which returns totals, not a ratio.
    with pytest.raises(NoRuleMatchError):
        OfflineBackend().to_sql(question, schema="")


# --------------------------------------------------------------------------- #
# Growth: the month-over-month rule declines other cadences and breakdowns
# --------------------------------------------------------------------------- #
# The growth rule keys on "revenue growth", which people use for change at any
# interval and for any slice. Its SQL compares each 2024 month with the one
# before for the business as a whole, so anything else must decline rather
# than receive those twelve rows. _TOTALS_ONLY closes the fall-through: the
# revenue-by-quarter, -region and -category rules return totals, not change.

_MOM_MARKER = "LAG(revenue) OVER (ORDER BY month)"


@pytest.mark.parametrize(
    "question",
    [
        "Show revenue growth by month.",
        "What is the monthly revenue growth?",
        "Show revenue growth for each month.",
        "What was our month over month revenue growth in 2024?",
    ],
)
def test_monthly_growth_phrasings_still_reach_the_growth_rule(question):
    # The month exemption in _MONTHLY_CHANGE_ONLY: "by month" and "for each
    # month" are breakdowns in _GROUPED, but they are the one this SQL computes.
    assert _MOM_MARKER in OfflineBackend().to_sql(question, schema="")


@pytest.mark.parametrize(
    "question",
    [
        # Other cadences.
        "What was year-over-year revenue growth?",
        "Show YoY revenue growth.",
        "Show quarter-over-quarter revenue growth.",
        "Show quarter on quarter sales growth.",
        "Show week-over-week revenue growth.",
        "Show quarterly revenue growth.",
        "What is the annual revenue growth?",
        # Breakdowns the growth SQL does not compute.
        "Show revenue growth by region.",
        "Show sales growth by product.",
        "Show revenue growth for each category.",
        "Show year-over-year revenue growth by category.",
        # Change questions that would otherwise fall through to a totals rule.
        "How has revenue by region changed?",
        "How did revenue grow by quarter?",
    ],
)
def test_growth_questions_the_sql_cannot_answer_decline(question):
    with pytest.raises(NoRuleMatchError):
        OfflineBackend().to_sql(question, schema="")


def test_per_category_monthly_change_is_the_only_rule_for_its_question():
    # "trend by category" still means a monthly series per category, and the
    # per-category rule answers it; only non-monthly cadences decline there.
    assert "PARTITION BY category" in OfflineBackend().to_sql(
        "Show the revenue trend by category.", schema=""
    )
    # Before the cadence guards this gold question was also claimed by the
    # whole-business growth rule and by revenue-by-category, and reached the
    # per-category rule only by being registered first.
    backend = OfflineBackend()
    question = "How has revenue by category changed month over month?"
    assert len(backend.matching_rule_indexes(question)) == 1
    sql = backend.to_sql(question, schema="")
    assert "PARTITION BY category" in sql


@pytest.mark.parametrize(
    "question",
    [
        "Show revenue by quarter in 2024.",
        "Show quarterly sales.",
        "Show revenue by region",
        "Show revenue by category",
    ],
)
def test_totals_rules_keep_their_plain_questions(question):
    # _TOTALS_ONLY must decline change words only, not the breakdowns
    # themselves.
    assert _MOM_MARKER not in OfflineBackend().to_sql(question, schema="")
