"""The offline backend's question catalog: the rules themselves.

Separated from :mod:`nl2sql.llm` because this module is *data* and that one is
*logic*. ``OfflineBackend`` is about seventy lines of matching and diagnostics;
the catalog it scans is two thousand lines of regex/SQL pairs plus the reasoning
for each. Holding both in one file made the class read as though it were far
more complicated than it is, and buried the four methods that actually decide
anything under the table they consult.

The split is along the axis that changes: adding a question pattern touches this
file only, and changing how questions are routed touches ``llm.py`` only. Nothing
here imports from ``llm``, so the dependency runs one way.

Ordering is load-bearing and is preserved exactly. ``OfflineBackend`` resolves a
question first-rule-wins, so a rule's position in this list is its matching
priority, and narrow rules are registered ahead of the broad ones that would
otherwise shadow them. Each entry's comment records why it sits where it does.
``tests/test_rule_catalog.py`` asserts that every rule is still reachable, which
is what makes a reordering here fail loudly rather than silently.
"""

from __future__ import annotations

import re

#: Phrases that scope a question to a period — a relative window ("in the last
#: 7 days", "this quarter", "past few months") or an explicit calendar year
#: ("in 2023"). Used only as the body of :data:`_UNSCOPED_ONLY`.
#:
#: The single optional ``\w+`` between the qualifier and the unit is what lets
#: one alternative cover "last month", "last 7 days" and "past few weeks"
#: without enumerating the fillers.
#:
#: "weekend" is listed as its own unit because ``weeks?\b`` does not match it
#: (the word continues past "week"), and without it "how many orders did we
#: get this weekend?" fell through to the unscoped order count — the exact
#: silent substitution :data:`_UNSCOPED_ONLY` exists to prevent.
_RELATIVE_PERIOD = (
    r"\b(?:last|past|previous|this|current)\s+(?:\w+\s+)?"
    r"(?:day|week|weekend|month|quarter|year)s?\b"
)
_PERIOD_SCOPED = _RELATIVE_PERIOD + r"|\b(?:19|20)\d{2}\b"

#: Prefix for a rule whose SQL aggregates over a whole table with no date
#: filter, e.g. ``SELECT COUNT(*) FROM orders``.
#:
#: Those rules are registered last and phrased broadly on purpose ("how many
#: orders"), so a question that *scopes* the same aggregate to a period falls
#: through to them and gets answered with the unscoped total. The answer looks
#: right — it is a plausible number, correctly labelled "order_count" — while
#: silently ignoring the window the user asked about, which is the most
#: dangerous way for this catalog to be wrong.
#:
#: A negative lookahead anchored at ``\A`` is the narrowest fix available: the
#: rule keeps matching every unscoped phrasing it used to, and declines only
#: when the question carries a period the SQL does not honour. Declining routes
#: the question to ``NoRuleMatchError``, so the CLI says it has no rule and
#: suggests nearer catalog questions instead of inventing an answer.
#:
#: Periods the catalog *does* implement are unaffected: their rules ("orders in
#: the last 30 days", "revenue by month in 2024") are registered earlier and
#: win under first-match resolution before these are consulted.
_UNSCOPED_ONLY = rf"\A(?!.*(?:{_PERIOD_SCOPED}))"

#: The calendar year that the year-pinned time-series rules hardcode in their
#: SQL (``WHERE o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'``).
#: It is the last complete year in the sample data. Kept as one constant so the
#: guard below and ``tests/test_pinned_year.py`` agree on which year that is.
PINNED_YEAR = 2024

#: Prefix for a rule whose SQL is pinned to :data:`PINNED_YEAR`.
#:
#: The sibling of :data:`_UNSCOPED_ONLY` for the opposite kind of rule. Those
#: rules ignore a period they were asked about; these *substitute* one. "Show
#: revenue by quarter in 2023." used to match the quarterly rule and come back
#: as four rows labelled 2024-Q1 .. 2024-Q4: an answer about the wrong year,
#: and worse than declining, because nothing in the CLI output says the year
#: in the question was replaced.
#:
#: The guard declines any *other* calendar year and any relative window ("last
#: 6 months", "this year"), because the SQL honours neither. It does not
#: decline a question that names no period at all: "show revenue by quarter"
#: still returns 2024, which the result labels make visible (``2024-Q1``,
#: ``2024-01``). That is a narrower, labelled default rather than a silent
#: substitution, and changing it would mean parameterising the year, which is
#: a feature rather than a guard.
_PINNED_YEAR_ONLY = (
    rf"\A(?!.*(?:{_RELATIVE_PERIOD}|\b(?!{PINNED_YEAR}\b)(?:19|20)\d{{2}}\b))"
)

#: Prefix that declines a question bounding its time span with a connective
#: rather than a named period: "since March", "within 90 days", "recently".
#:
#: :data:`_UNSCOPED_ONLY` only recognises a named window ("last 30 days",
#: "2023"), which is enough for rules whose phrasing rarely carries anything
#: else. It is not enough for "customers with no orders since March": that
#: question names no period the guard knows, yet it plainly asks about a
#: window. Kept separate (and used only by the never-ordered rule's "no
#: orders" alternative) so the broad aggregate rules do not suddenly decline
#: phrasings such as "average order value before discounts".
_NO_WINDOW_CONNECTIVE = (
    r"\A(?!.*\b(?:since|within|recent(?:ly)?|lately|before|after|during|until)\b)"
)

#: Phrases that ask for a *breakdown* — one row per group — rather than a single
#: number: "by region", "per category", "in each region", "for every month".
#: Used only as the body of :data:`_UNGROUPED_ONLY`.
#:
#: The dimensions are enumerated rather than matched as a bare ``by \w+``,
#: because "by" is not reliably a grouping word in English: "orders placed by
#: customers" and "revenue by the end of March" both carry it without asking
#: for a GROUP BY. Listing the columns this schema can actually group on keeps
#: the guard from declining questions it has no business declining.
_GROUPED = (
    r"\b(?:by|per|across)\s+(?:each\s+|every\s+)?"
    r"(?:regions?|categor(?:y|ies)|months?|quarters?|years?|weeks?|days?"
    r"|products?|customers?|segments?|tiers?)\b"
    r"|\b(?:in|for|within|across)\s+(?:each|every)\b"
    r"|\beach\s+(?:regions?|categor(?:y|ies)|months?|quarters?|years?|weeks?"
    r"|days?|products?|customers?)\b"
)

#: Prefix for a rule whose SQL returns one row for the whole table, e.g.
#: ``SELECT COUNT(*) FROM customers``.
#:
#: The sibling of :data:`_UNSCOPED_ONLY`, guarding the same catch-all rules
#: against the same failure in the other dimension. Those rules are phrased
#: broadly ("how many customers"), so "how many customers are in each region?"
#: used to fall through to the customer-count rule and be answered with the
#: single number 120 — a plausible, correctly labelled figure that silently
#: drops the grouping the question was entirely about.
#:
#: Grouping the catalog *does* implement is unaffected, for the same reason
#: periods are: "revenue by category" and "average order value by region" have
#: their own rules registered earlier, and first-match resolution reaches them
#: before these. What this guard changes is only the fall-through: a breakdown
#: the catalog cannot compute now raises ``NoRuleMatchError`` and gets the CLI's
#: nearest-question suggestions, instead of a total wearing a breakdown's label.
_UNGROUPED_ONLY = rf"\A(?!.*(?:{_GROUPED}))"

#: Prefix for a one-row rule whose *own* question says "per customer", e.g.
#: average revenue per customer (ARPU).
#:
#: :data:`_UNGROUPED_ONLY` cannot guard such a rule, because "per customer" is
#: one of the breakdowns it declines: "revenue by customer" and "revenue per
#: customer" share a preposition but not a meaning. Left unguarded, the ARPU
#: rule answered "average revenue per customer by category" (or "... for each
#: month", "... by quarter") with its single all-customers figure — the same
#: silently dropped grouping the sibling guard exists to stop.
#:
#: This is :data:`_UNGROUPED_ONLY` with one exemption. The inner negative
#: lookahead runs at each position where a :data:`_GROUPED` phrase could start
#: and vetoes only the literal "per customer(s)"; every other breakdown in the
#: question still makes the rule decline. "per each customer" is not exempted
#: and declines, which is the safe direction for a phrasing nobody uses.
_UNGROUPED_EXCEPT_PER_CUSTOMER = (
    rf"\A(?!.*(?:(?!\bper\s+customers?\b)(?:{_GROUPED})))"
)

#: A comparison at a cadence other than monthly: "year-over-year", "quarter on
#: quarter", "YoY", "quarterly growth", "weekly growth". Used only as part of
#: :data:`_MONTHLY_CHANGE_ONLY`.
#:
#: "monthly" is deliberately absent: it is the cadence these rules compute.
#: "WoW" is absent too, because as a bare word it is far more often an
#: exclamation than "week over week", and a missed decline on a phrasing that
#: rare is cheaper than declining an ordinary question.
_NON_MONTHLY_CADENCE = (
    r"\b(?:year|quarter|week|day)[- ]?(?:over|on)[- ]?(?:year|quarter|week|day)\b"
    r"|\b(?:yoy|qoq)\b"
    r"|\b(?:annual(?:ly)?|yearly|quarterly|weekly|daily)\b"
)

#: Prefix for a rule whose SQL compares each month with the previous month,
#: for the business as a whole.
#:
#: Its pattern keys on "revenue growth", which is how people ask about change
#: at *any* cadence and for *any* slice. Unguarded, "year-over-year revenue
#: growth", "quarterly revenue growth" and "revenue growth by region" all came
#: back as the same twelve month-over-month rows: well-formed, labelled
#: ``month`` / ``revenue_change``, and an answer to a different question. On
#: this dataset year-over-year is not even answerable, because the orders span
#: a single calendar year; declining is the only honest result.
#:
#: The rule declines (a) any non-monthly cadence and (b) any breakdown in
#: :data:`_GROUPED` except by month itself. Part (b) uses the same exemption
#: technique as :data:`_UNGROUPED_EXCEPT_PER_CUSTOMER`: the inner negative
#: lookahead runs at each position a grouping phrase could start and vetoes
#: only the month forms ("by month", "for each month", "each month"), so "show
#: revenue growth by month" still matches while "by region" or "for each
#: product" declines. Per-category change has its own, earlier rule.
_MONTHLY_CHANGE_ONLY = (
    rf"\A(?!.*(?:{_NON_MONTHLY_CADENCE}))"
    r"(?!.*(?:(?!\b(?:by|per|across)\s+(?:each\s+|every\s+)?months?\b"
    r"|\b(?:in|for|within|across)\s+(?:each|every)\s+months?\b"
    rf"|\beach\s+months?\b)(?:{_GROUPED})))"
)

#: Prefix for a rule that returns revenue *totals* per group, declining a
#: question that asks how revenue *changed*: "growth", "grew", "trend",
#: "change".
#:
#: The companion of :data:`_MONTHLY_CHANGE_ONLY`. Once the month-over-month
#: rule stopped answering "quarterly revenue growth" and "revenue growth by
#: region", those questions fell through to the revenue-by-quarter and
#: revenue-by-region rules, which return four (or four regional) totals with no
#: comparison in them: the breakdown asked for, without the change that was the
#: point of asking. No rule computes growth per region, per category or per
#: quarter, so declining is the honest answer. Change per category *by month*
#: has its own rule, registered earlier, and is unaffected.
_TOTALS_ONLY = (
    r"\A(?!.*\b(?:growth|grow(?:s|n|ing)?|grew|trend(?:s|ing)?"
    r"|chang(?:e|ed|es|ing))\b)"
)

#: A question whose *subject* is one member of a grouping: "which region has
#: the highest average order value?", "what month had the most orders?". Used
#: only as the body of :data:`_WHOLE_TABLE_ONLY`.
#:
#: The optional "of the/our" covers "which of our regions ...". An adjective
#: between the question word and the dimension ("which sales region") is not
#: recognised. That is a known limit rather than an oversight: allowing an
#: arbitrary word there would also catch "what total revenue ...", which is
#: the question several of the guarded rules exist to answer.
_PICKS_A_GROUP = (
    r"\b(?:which|what)\s+(?:of\s+(?:the|our)\s+)?"
    r"(?:regions?|categor(?:y|ies)|months?|quarters?|years?|weeks?|days?"
    r"|products?|customers?|segments?|tiers?)\b"
)

#: Prefix for a rule whose SQL returns one figure for the whole table, e.g.
#: ``SELECT ROUND(AVG(order_total), 2) AS average_order_value``.
#:
#: The fifth guard of the family, and the closest relative of
#: :data:`_UNGROUPED_ONLY`. That guard recognises a breakdown by its
#: preposition ("by region", "in each month"). A question can ask for a
#: per-group comparison without one, by naming the grouping as its subject:
#: "which region has the highest average order value?". That used to match the
#: average-order-value rule on the words "average order value" and come back as
#: the single all-orders figure: one number, correctly labelled, that does not
#: name a region at all.
#:
#: It is a separate constant, not a fourth alternative inside :data:`_GROUPED`,
#: because :data:`_UNGROUPED_ONLY` also guards rules that return a *list* of
#: customers ("which customers placed the most orders?", "which customers have
#: never placed an order?"). For those, "which customers" is exactly the
#: question the rule answers. Only a rule that returns a single figure can be
#: sure a "which <group>" question is not its own, so this prefix belongs on
#: one-row rules only; ``tests/test_whole_table_guard.py`` runs every rule
#: carrying it against the sample database and fails if one returns more than
#: one row.
#:
#: Comparisons the catalog *does* implement are unaffected, for the same reason
#: as with the sibling guards: "which region has the most customers?" and
#: "which month had the highest revenue?" are matched by rules registered
#: earlier. What changes is only the fall-through, which now raises
#: ``NoRuleMatchError`` and gets the CLI's nearest-question suggestions.
_WHOLE_TABLE_ONLY = rf"\A(?!.*{_PICKS_A_GROUP})"

#: The values of the two categorical columns in the sample schema,
#: ``customers.region`` and ``products.category``, keyed by column name. They
#: mirror ``REGIONS`` and ``CATEGORIES`` in ``scripts/build_sample_db.py``;
#: ``tests/test_value_filter_guard.py`` compares this against the built
#: database, so the two cannot drift apart unnoticed.
DIMENSION_VALUES: dict[str, tuple[str, ...]] = {
    "region": ("North", "South", "East", "West"),
    "category": ("Electronics", "Home", "Office", "Fitness"),
}

#: One of :data:`DIMENSION_VALUES` used as a word in a question. Each column is
#: a named group, so a match reports which column the value belongs to. A
#: region may carry "-ern" ("the northern region"). The word boundaries keep
#: "lowest" from reading as "West" and "at least" from reading as "East".
_NAMED_VALUE = re.compile(
    r"\b(?:(?P<region>"
    + "|".join(DIMENSION_VALUES["region"])
    + r")(?:ern)?|(?P<category>"
    + "|".join(DIMENSION_VALUES["category"])
    + r"))\b",
    re.I,
)


def named_value(question: str) -> tuple[str, str] | None:
    """Return the ``(column, value)`` a question names, or ``None``.

    "What is the total revenue in the West?" returns ``("region", "West")``.
    The value comes back in the spelling the database stores, whatever case the
    question used.

    This is the sixth guard of the family and the only one that is not a
    per-rule prefix. Every SQL string in the catalog aggregates over all
    regions and all categories; none has a ``WHERE region = ...``. A question
    that names one value therefore cannot be answered by *any* rule, yet it
    used to match whichever rule recognised the rest of its words: "total
    revenue in the West" returned the all-store total, and "how many customers
    are in the North region?" returned every customer. Both are plausible,
    correctly labelled figures for a different question.

    Because the reason applies to the whole catalog, the check runs once per
    question in :meth:`nl2sql.llm.OfflineBackend.matching_rule_indexes`. A
    prefix on each of seventy patterns would be seventy chances to leave one
    out, and would put this word list into every pattern that ``nl2sql rules``
    prints and searches.

    ``tests/test_value_filter_guard.py`` fails if a rule's SQL ever contains
    one of these values as a literal. That is the signal that a rule now
    filters on a value, and that this blanket check has to become a per-rule
    one.

    Known limits: product and customer names are not covered, and a value used
    as an ordinary word ("customers who work from home") is declined too.
    Declining is the safe direction, since the CLI then offers the nearest
    questions the catalog does answer.
    """
    match = _NAMED_VALUE.search(question)
    if match is None or match.lastgroup is None:
        return None
    column = match.lastgroup
    spelled = match.group(column).lower()
    value = next(v for v in DIMENSION_VALUES[column] if v.lower() == spelled)
    return column, value

#: Words that invert a ranking: the question wants the *low* end of a list.
#: Used only as the body of :data:`_DESCENDING_ONLY`.
_ASCENDING_RANK = r"\b(?:bottom|worst|least|lowest|fewest|smallest|weakest)\b"

#: Prefix for a leaderboard rule whose SQL is ``ORDER BY ... DESC LIMIT n``.
#:
#: The third guard of the family, for a third way a broad matcher can answer a
#: question it was not asked. "Top products by revenue" was matched in part by
#: ``products?.*by revenue``, so "what are the bottom 5 products by revenue?"
#: reached it and came back as the five *best* products; the top-customers rule
#: matched ``customers?.*spent``, so "which customers spent the least?" returned
#: the five biggest spenders. Both results are correctly labelled and plausible,
#: and exactly backwards, which is worse than no answer at all.
#:
#: Declining is the fix here rather than flipping the sort order inside the
#: rule, because a rule's SQL is fixed text: the guard lets the descending rule
#: stay what it is, and the ascending questions the catalog does implement get
#: their own rule. "At least" is declined along with the superlatives. That is
#: deliberate — "customers who spent at least $500" is a threshold filter, which
#: no leaderboard rule computes either.
_DESCENDING_ONLY = rf"\A(?!.*{_ASCENDING_RANK})"

#: A window of exactly one week, spelled the ways a question names it: "7-day",
#: "seven day", "1-week", "one week". Used only inside :data:`_OTHER_WINDOW`.
_WEEK_WINDOW = r"\b(?:7|seven)[-\s]?days?\b|\b(?:1|one)[-\s]?weeks?\b"

#: A window length, or a non-daily series, that the moving-average SQL does not
#: compute. Two shapes:
#:
#: * an explicit length that is not one week ("30-day", "3-month", "fourteen
#:   day"). The negative lookahead in front of the length is what exempts
#:   "7-day": the length is only counted when it does not start a week window.
#:   Numbers are spelled out from a closed list rather than as ``\w+`` on
#:   purpose, because ``\w+\s+day`` would also match "per day" and decline the
#:   daily question the rule exists for;
#: * a coarser series ("monthly", "quarterly", "yearly", "annual") or weekly
#:   *revenue* as the thing being averaged. "A rolling weekly average" is the
#:   7-day window and stays answerable; "a rolling average of weekly revenue"
#:   asks for a series of weeks, which the SQL does not produce.
_OTHER_WINDOW = (
    rf"(?!{_WEEK_WINDOW})"
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
    r"twelve|fourteen|twenty|thirty|sixty|ninety)[-\s]?"
    r"(?:day|week|month|quarter|year)s?\b"
    r"|\b(?:monthly|quarterly|yearly|annual|annually)\b"
    r"|\bweekly\s+(?:revenue|sales|totals?)\b"
)

#: Prefix for the moving-average rule, whose SQL is fixed at
#: ``ROWS BETWEEN 6 PRECEDING AND CURRENT ROW`` over every day on record.
#:
#: The fourth guard of the family. The rule's matcher accepts any "moving
#: average", so "show the 30-day moving average" and "a 3-month rolling
#: average" used to come back as the 7-day series. The output column is named
#: ``avg_7day_revenue``, so the substitution is visible to a careful reader,
#: but the answer is still to a different question, and a smoothed line looks
#: equally plausible at any window. Declining routes these to
#: ``NoRuleMatchError`` and the "did you mean" suggestions, which name the
#: 7-day rule. Period scopes ("in 2023", "last 90 days") are declined too, for
#: the same reason as :data:`_UNSCOPED_ONLY`: the calendar spine runs from the
#: first order to the last and honours no date filter.
#:
#: Parameterising the window would be the feature; this is only the guard.
_WEEK_WINDOW_ONLY = rf"\A(?!.*(?:{_PERIOD_SCOPED}))(?!.*(?:{_OTHER_WINDOW}))"


def build_catalog() -> list[tuple[re.Pattern[str], str]]:
    """Return the ordered rule catalog: one ``(matcher, sql)`` pair per question.

    Built fresh on each call rather than held as a module-level constant, so no
    caller can mutate a list every :class:`~nl2sql.llm.OfflineBackend` shares.
    Compiling the patterns costs microseconds and happens once per backend, not
    once per question.
    """
    return [
        # Monthly cohort retention: for each acquisition cohort (customers
        # grouped by the month of their *first* order), what share of that
        # cohort ordered again N months later. This is the standard retention
        # grid -- one row per (cohort, month offset) cell -- and it is the
        # only rule here that measures behavior *relative to each customer's
        # own start date* rather than against the calendar.
        #
        # It is registered first because its vocabulary (cohort / retention /
        # retained) is the narrowest in the catalog and no other rule uses
        # any of those words, so it cannot shadow anything -- while several
        # broad rules below would otherwise swallow it. "How many customers
        # are retained after their first purchase?" is a retention question,
        # but it also contains "how many customers", which the customer-count
        # rule matches; first-rule-wins ordering is what keeps it here.
        #
        # Three CTEs keep each step separable: ``first_order`` assigns every
        # customer their cohort; ``cohort_size`` is the denominator (the
        # cohort's headcount, computed once so it is not re-derived per
        # cell); ``activity`` lists the distinct months each customer was
        # active in, tagged with their cohort.
        #
        # The month offset is deliberately arithmetic on the 'YYYY-MM'
        # strings rather than a date function: SQLite has no month-difference
        # builtin, and julianday() measures *days*, which would make offsets
        # drift across months of unequal length. Converting each month to an
        # absolute month number (year * 12 + month) and subtracting gives an
        # exact whole-month distance. COUNT(DISTINCT customer_id) is used
        # rather than COUNT(*) so the numerator is unambiguously "customers",
        # independent of how ``activity`` happens to be deduplicated.
        #
        # Offset 0 is every cohort's own first month, so its retention is
        # 100% by construction -- that row is the baseline the later
        # percentages are read against, not a result.
        (
            re.compile(r"\bcohorts?\b|\bretention\b|\bretained\b", re.I),
            """
            WITH first_order AS (
                SELECT customer_id,
                       strftime('%Y-%m', MIN(order_date)) AS cohort_month
                FROM orders
                GROUP BY customer_id
            ),
            cohort_size AS (
                SELECT cohort_month, COUNT(*) AS customers
                FROM first_order
                GROUP BY cohort_month
            ),
            activity AS (
                SELECT DISTINCT f.cohort_month AS cohort_month,
                       o.customer_id AS customer_id,
                       strftime('%Y-%m', o.order_date) AS active_month
                FROM orders o
                JOIN first_order f ON f.customer_id = o.customer_id
            )
            SELECT a.cohort_month,
                   (CAST(substr(a.active_month, 1, 4) AS INTEGER) * 12
                    + CAST(substr(a.active_month, 6, 2) AS INTEGER))
                   - (CAST(substr(a.cohort_month, 1, 4) AS INTEGER) * 12
                      + CAST(substr(a.cohort_month, 6, 2) AS INTEGER))
                       AS month_offset,
                   s.customers AS cohort_size,
                   COUNT(DISTINCT a.customer_id) AS active_customers,
                   ROUND(
                       100.0 * COUNT(DISTINCT a.customer_id) / s.customers, 1
                   ) AS retention_pct
            FROM activity a
            JOIN cohort_size s ON s.cohort_month = a.cohort_month
            GROUP BY a.cohort_month, month_offset
            ORDER BY a.cohort_month, month_offset
            """,
        ),
        # Time to first order, by signup cohort: for each month of signups,
        # how many of those customers ever placed an order, and how long the
        # ones who did took to do it. This is the activation view -- the only
        # rule in the catalog anchored on ``customers.signup_date`` as a
        # per-customer clock rather than as a calendar bucket to count in.
        #
        # Registered second, immediately after cohort retention, for the same
        # reason: its vocabulary is narrow (a duration word plus "first
        # order"/"first purchase", or "activation rate") and no other rule
        # uses it, while broader rules further down would otherwise swallow
        # phrasings like "how long before a new customer places their first
        # order". Retention keeps priority over it because a question that
        # says both "retained" and "first purchase" is a retention question.
        #
        # LEFT JOIN, not JOIN: a customer who never ordered is the entire
        # point of the activation rate, and an inner join would silently drop
        # them and report 100% for every month. COUNT(*) therefore counts
        # signups and COUNT(f.customer_id) counts the subset that converted,
        # since COUNT of a column skips NULLs.
        #
        # avg_days_to_first_order is likewise an average over converted
        # customers only, for the same NULL-skipping reason -- there is no
        # defensible number of days to attribute to someone who has not
        # ordered yet. It is NULL for a month in which nobody converted.
        #
        # Reading caveat, and the reason this is grouped by signup month at
        # all: the most recent cohorts are censored. Someone who signed up
        # weeks before the last order in the database has had far less time
        # to convert than a cohort from a year earlier, so a declining
        # activation_pct down the final rows is an artifact of the window,
        # not a trend. The same goes the other way: a cohort that signed up
        # before the earliest order in the database carries the gap to that
        # date inside its average, which is why the 2023 cohorts of the
        # sample data average far more days than the 2024 ones. Splitting by
        # cohort is what makes both effects legible; a single blended
        # average would bury them in one number.
        (
            re.compile(
                r"\b(?:time|days?|long|lag)\b[^?]*"
                r"\bfirst\s+(?:order|purchase)\b"
                r"|\bsign\s?-?up\s+to\s+(?:their\s+)?first\s+"
                r"(?:order|purchase)\b"
                r"|\bactivation\s+rate\b",
                re.I,
            ),
            """
            WITH first_order AS (
                SELECT customer_id, MIN(order_date) AS first_order_date
                FROM orders
                GROUP BY customer_id
            )
            SELECT strftime('%Y-%m', c.signup_date) AS signup_month,
                   COUNT(*) AS customers,
                   COUNT(f.customer_id) AS activated,
                   ROUND(100.0 * COUNT(f.customer_id) / COUNT(*), 1)
                       AS activation_pct,
                   ROUND(
                       AVG(julianday(f.first_order_date)
                           - julianday(c.signup_date)),
                       1
                   ) AS avg_days_to_first_order
            FROM customers c
            LEFT JOIN first_order f ON f.customer_id = c.id
            GROUP BY signup_month
            ORDER BY signup_month
            """,
        ),
        # Acquisition mix: which category each customer's *first* order came
        # from, aggregated into the share of the customer base each category
        # brought in. Activation above asks whether and how fast a signup
        # converts; this asks what they converted *on*, which is the question
        # behind deciding where to spend to win new customers.
        #
        # Registered third, behind the two rules above and ahead of everything
        # else, on the same narrow-vocabulary reasoning: it needs "category"
        # next to a first-purchase notion, which no other rule uses, while the
        # broad "revenue by category" and category-share rules further down
        # would otherwise swallow any phrasing containing the word. Retention
        # and activation keep priority because a question that says both
        # "retention" and "first order" is a retention question.
        #
        # Three CTEs, each doing one thing:
        #   * ``first_order`` picks one order per customer. ROW_NUMBER() over
        #     (order_date, id) rather than MIN(order_date), because two orders
        #     can share a date and MIN would then match both, silently
        #     double-counting that customer. The id tiebreaker makes the choice
        #     deterministic -- the same idiom the new-vs-returning rule uses.
        #   * ``category_spend`` totals that order's line items per category.
        #   * ``primary_category`` keeps the highest-spending category per
        #     customer, breaking ties by category name so the result is stable.
        #
        # That last step is an *attribution choice* and the one thing to defend
        # here: 78 of the 115 customers in the sample data have a first order
        # spanning more than one category, so "the" acquiring category does not
        # exist in the data and has to be defined. Attributing the customer to
        # where they spent the most treats the largest line as the reason for
        # the visit, and -- unlike counting the customer once per category
        # present -- partitions the base exactly once, so ``customers_acquired``
        # sums to the number of customers who have ordered and the percentages
        # sum to 100. The alternative is defensible too, but it yields a column
        # that sums to ~196% here, which reads as a bug in a report even when it
        # is not. The tradeoff is that a narrowly-lost second category is
        # invisible; this is a mix question, not a basket question, and the
        # market-basket rule already covers what else rides along in an order.
        (
            re.compile(
                r"\bcategor(?:y|ies)\b[^?]*"
                r"\b(?:buy|bought|purchase[ds]?|order(?:ed)?|start(?:s|ed)?)\b"
                r"[^?]*\bfirst\b|"
                r"\bfirst\b[^?]*\b(?:buy|bought|purchase[ds]?|order(?:ed)?)\b"
                r"[^?]*\bcategor(?:y|ies)\b|"
                r"\bfirst\s+(?:order|purchase)\b[^?]*\bcategor(?:y|ies)\b|"
                r"\bcategor(?:y|ies)\b[^?]*\bfirst\s+(?:order|purchase)\b|"
                r"\bacquisition\s+categor(?:y|ies)\b|"
                r"\bcategor(?:y|ies)\b[^?]*\bacquires?\b",
                re.I,
            ),
            """
            WITH first_order AS (
                SELECT order_id, customer_id
                FROM (
                    SELECT o.id AS order_id,
                           o.customer_id AS customer_id,
                           ROW_NUMBER() OVER (
                               PARTITION BY o.customer_id
                               ORDER BY o.order_date, o.id
                           ) AS seq
                    FROM orders o
                )
                WHERE seq = 1
            ),
            category_spend AS (
                SELECT f.customer_id AS customer_id,
                       p.category AS category,
                       SUM(oi.quantity * oi.unit_price) AS category_total
                FROM first_order f
                JOIN order_items oi ON oi.order_id = f.order_id
                JOIN products p ON p.id = oi.product_id
                GROUP BY f.customer_id, p.category
            ),
            primary_category AS (
                SELECT customer_id, category
                FROM (
                    SELECT customer_id,
                           category,
                           ROW_NUMBER() OVER (
                               PARTITION BY customer_id
                               ORDER BY category_total DESC, category
                           ) AS spend_rank
                    FROM category_spend
                )
                WHERE spend_rank = 1
            )
            SELECT category,
                   COUNT(*) AS customers_acquired,
                   ROUND(
                       100.0 * COUNT(*)
                       / (SELECT COUNT(*) FROM primary_category), 1
                   ) AS pct_of_customers
            FROM primary_category
            GROUP BY category
            ORDER BY customers_acquired DESC, category
            """,
        ),
        # Monthly sales for the pinned year, in either word order: "total
        # sales by month in 2024" and "break the 2024 total sales down by
        # month". Two details are deliberate:
        #
        # * The year is required by a lookahead, not by position. The old
        #   pattern wanted "2024" *after* the phrase, so the same question with
        #   the year first matched nothing.
        # * The inverted order needs its leading "break". Without that word,
        #   "are total sales down by month?" asks whether sales fell, and a
        #   twelve-row series does not answer a yes/no question.
        (
            re.compile(
                _PINNED_YEAR_ONLY + r"(?=.*\b2024\b).*"
                r"(?:total sales by month"
                r"|\bbreak\b.*total sales down by month)",
                re.I,
            ),
            """
            SELECT strftime('%Y-%m', o.order_date) AS month,
                   ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
            FROM orders o
            JOIN order_items oi ON oi.order_id = o.id
            WHERE o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'
            GROUP BY month
            ORDER BY month
            """,
        ),
        # Best and worst month by revenue. "Which month had the highest
        # revenue?" is a ranking of the monthly series, so it needs its own
        # rule: the monthly-sales rule above is year-scoped and returns the
        # whole series, and "total revenue" would answer with one number that
        # has no month in it.
        #
        # The rule answers BOTH ends in one two-row result rather than only the
        # end the question names. The pattern accepts "highest" and "lowest"
        # alike, and a rule that matched "worst month" but returned the best
        # one would be the backwards-answer failure the _DESCENDING_ONLY family
        # exists to prevent. Two labelled rows are correct for either wording
        # and let a reader see the spread, at the cost of one extra row.
        #
        # Three guards keep it from answering a question it was not asked:
        #   * _UNSCOPED_ONLY: SQL covers every month on record, so "best month
        #     in 2024" declines instead of ignoring the year.
        #   * the dimension lookahead: "which category had its best month?"
        #     wants a per-category answer this SQL cannot give.
        #   * growth/average: "best month for revenue growth" is a different
        #     measure, left to the growth rule.
        #
        # Ties break on the earlier month so the result is deterministic.
        (
            re.compile(
                _UNSCOPED_ONLY
                + r"\A(?!.*\b(?:categor(?:y|ies)|regions?|products?|customers?"
                r"|growth|average|avg|orders?)\b)"
                r".*(?:\b(?:highest|best|peak|biggest|strongest|top|lowest"
                r"|worst|weakest|slowest)\s+(?:revenue\s+|sales\s+)?months?\b"
                r"|\bmonths?\b[^?]*\b(?:highest|lowest|most|least|best|worst)"
                r"\b[^?]*\b(?:revenue|sales)\b)",
                re.I,
            ),
            """
            WITH monthly AS (
                SELECT strftime('%Y-%m', o.order_date) AS month,
                       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY month
            )
            SELECT 'highest' AS label, month, revenue
            FROM (SELECT * FROM monthly ORDER BY revenue DESC, month LIMIT 1)
            UNION ALL
            SELECT 'lowest' AS label, month, revenue
            FROM (SELECT * FROM monthly ORDER BY revenue ASC, month LIMIT 1)
            """,
        ),
        # Best and worst month *within each category*. The per-category
        # sibling of the best-and-worst-month rule above, which deliberately
        # declines "which category had its best month?" because its SQL ranks
        # one company-wide series. This rule fills that gap: one row per
        # category carrying the month with its highest revenue and the month
        # with its lowest. Categories can peak in different months, and that
        # is invisible both in the company-wide best month and in the
        # category-by-month table, which shows every month but ranks none.
        #
        # Both ends come back in one row for the same reason the company-wide
        # rule returns both: the pattern accepts "best" and "worst" alike, and
        # answering "worst month" with the best one is the backwards-answer
        # failure _DESCENDING_ONLY exists to prevent. Two ROW_NUMBER windows
        # over the same partition rank each category's months from both ends,
        # and conditional aggregation folds rank 1 of each into one row.
        # Ranking runs on unrounded revenue and ties break on the earlier
        # month, so the result is deterministic; rounding happens only in the
        # output columns.
        #
        # Guards, each declining a question this SQL cannot answer:
        #   * _UNSCOPED_ONLY: the SQL covers every month on record, so "best
        #     month in 2023" declines instead of ignoring the year.
        #   * the dimension lookahead: regions, customers and products are a
        #     different grouping; units, orders, growth and averages are a
        #     different measure.
        #   * a *per-category* phrase is required ("each category", "by
        #     category", "category's", "categories"), so the plain best-month
        #     question still reaches the company-wide rule above, and "which
        #     category had its best month?" keeps declining: it asks to pick
        #     one category, which a one-row-per-category table does not do.
        # It sits ahead of the category-by-month rule below, whose pattern
        # needs a "monthly"/"each month" style word and so does not compete
        # for these phrasings; the order is a precaution, not load-bearing.
        (
            re.compile(
                _UNSCOPED_ONLY
                + r"\A(?!.*\b(?:regions?|customers?|products?|growth|average|avg"
                r"|orders?|units?|sold|quantity)\b)"
                r"(?=.*(?:\b(?:each|every|per|by)\s+categor(?:y|ies)\b"
                r"|\bcategory's\b|\bcategories\b))"
                r".*(?:\b(?:highest|best|peak|biggest|strongest|top|lowest"
                r"|worst|weakest|slowest)\s+(?:revenue\s+|sales\s+)?months?\b"
                r"|\bmonths?\b[^?]*\b(?:highest|lowest|best|worst|strongest|weakest"
                r"|peak(?:ed)?)\b)",
                re.I,
            ),
            """
            WITH monthly AS (
                SELECT p.category AS category,
                       strftime('%Y-%m', o.order_date) AS month,
                       SUM(oi.quantity * oi.unit_price) AS revenue
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                JOIN products p ON p.id = oi.product_id
                GROUP BY p.category, month
            ),
            ranked AS (
                SELECT category,
                       month,
                       revenue,
                       ROW_NUMBER() OVER (
                           PARTITION BY category ORDER BY revenue DESC, month
                       ) AS high_rank,
                       ROW_NUMBER() OVER (
                           PARTITION BY category ORDER BY revenue ASC, month
                       ) AS low_rank
                FROM monthly
            )
            SELECT category,
                   MAX(CASE WHEN high_rank = 1 THEN month END) AS best_month,
                   ROUND(MAX(CASE WHEN high_rank = 1 THEN revenue END), 2)
                       AS best_revenue,
                   MAX(CASE WHEN low_rank = 1 THEN month END) AS worst_month,
                   ROUND(MAX(CASE WHEN low_rank = 1 THEN revenue END), 2)
                       AS worst_revenue
            FROM ranked
            GROUP BY category
            ORDER BY category
            """,
        ),
        # Monthly revenue per category -- a category time series, not the
        # single-number-per-category breakdown the plain "revenue by
        # category" rule returns. Analysts ask this to see *which* category
        # is carrying (or dragging) a total that looks flat overall, so the
        # per-category month-over-month change is reported alongside the
        # level.
        #
        # It is registered here, ahead of both the month-over-month growth
        # rule below and the plain "revenue by category" rule further down,
        # because either would otherwise answer these questions with the
        # wrong shape: "monthly revenue by category" currently matched the
        # category rule and silently dropped the month dimension, and
        # "revenue by category month over month" matched the growth rule and
        # silently dropped the category dimension. Both returned a plausible
        # table, which is what makes the shadowing worth guarding: the
        # answer looks right until you notice a dimension is missing. The
        # pattern demands a category word *and* a monthly/trend word, in
        # either order, so a single-dimension question still falls through
        # to its own rule.
        #
        # ``LAG`` is partitioned by category so each category's series is
        # compared against itself; without the PARTITION BY the lag would
        # walk across the category boundary and compare, say, Fitness's
        # January against Electronics' December. The prior month is lifted
        # into its own CTE column rather than repeating the window
        # expression, so the absolute and percentage change are provably
        # derived from the same prior value. The first month of each
        # category is NULL in both change columns -- there is no prior month
        # to compare against, and NULL is the honest answer rather than 0.
        #
        # A category with no sales in some month produces no row for it, so
        # the lag then reaches back to the last month that *did* have sales.
        # On this dataset every category sells every month, so it does not
        # arise; the ``month`` column is returned precisely so a reader can
        # see a gap rather than have it silently smoothed over.
        (
            re.compile(
                _PINNED_YEAR_ONLY
                + rf"(?!.*(?:{_NON_MONTHLY_CADENCE}))"
                + r".*(?:categor(?:y|ies).*(?:monthly|by\s+month|per\s+month|"
                r"each\s+month|over\s+time|month[- ]over[- ]month|trend)|"
                r"(?:monthly|by\s+month|per\s+month|each\s+month|over\s+time|"
                r"month[- ]over[- ]month|trend).*categor(?:y|ies))",
                re.I,
            ),
            """
            WITH monthly AS (
                SELECT p.category AS category,
                       strftime('%Y-%m', o.order_date) AS month,
                       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                JOIN products p ON p.id = oi.product_id
                WHERE o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'
                GROUP BY category, month
            ),
            with_prior AS (
                SELECT category,
                       month,
                       revenue,
                       LAG(revenue) OVER (
                           PARTITION BY category
                           ORDER BY month
                       ) AS prior_revenue
                FROM monthly
            )
            SELECT category,
                   month,
                   revenue,
                   ROUND(revenue - prior_revenue, 2) AS revenue_change,
                   ROUND(100.0 * (revenue - prior_revenue) / prior_revenue, 1)
                       AS revenue_change_pct
            FROM with_prior
            ORDER BY category, month
            """,
        ),
        # Month-over-month revenue growth for the business as a whole. A
        # ``LAG`` window function over a monthly-revenue CTE yields each
        # month's change from the previous month; the first month's change is
        # NULL because there is no prior month to compare against. It is
        # placed ahead of the broad "total revenue" rule so "revenue growth"
        # phrasings are not shadowed by it, and behind the per-category rule
        # above so a question naming a category keeps that dimension.
        #
        # Guarded by _MONTHLY_CHANGE_ONLY: "revenue growth" alone does not say
        # monthly, so "year-over-year revenue growth" or "revenue growth by
        # region" must decline rather than receive these monthly rows.
        (
            re.compile(
                _PINNED_YEAR_ONLY
                + _MONTHLY_CHANGE_ONLY
                + r".*(?:month[- ]over[- ]month|(revenue|sales)\s+growth|"
                r"growth.*(revenue|sales))",
                re.I,
            ),
            """
            WITH monthly AS (
                SELECT strftime('%Y-%m', o.order_date) AS month,
                       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                WHERE o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'
                GROUP BY month
            )
            SELECT month,
                   revenue,
                   ROUND(revenue - LAG(revenue) OVER (ORDER BY month), 2)
                       AS revenue_change
            FROM monthly
            ORDER BY month
            """,
        ),
        # Cumulative (running-total) revenue by month for 2024. A first CTE
        # totals each month's revenue; the outer query then carries a running
        # sum with SUM(revenue) OVER (ORDER BY month ROWS BETWEEN UNBOUNDED
        # PRECEDING AND CURRENT ROW) -- an *explicit window frame* that sums
        # every month up to and including the current one. This differs from
        # the other window rules here: LAG (month-over-month) looks one row
        # back, and the category-share rule's SUM(...) OVER () has an empty,
        # unordered frame that spans the whole result; an ordered ROWS frame
        # is what turns a plain total into a progressive running total. The
        # final row's cumulative value therefore equals total 2024 revenue.
        # It requires a cumulative/running-total phrasing and is registered
        # ahead of the broad "total revenue" rule so it is not shadowed.
        (
            re.compile(
                _PINNED_YEAR_ONLY
                + r".*(?:cumulative\s+(revenue|sales)|"
                r"running\s+(total|sum)\s+(of\s+)?(revenue|sales)|"
                r"(revenue|sales)\s+running\s+total|"
                r"(revenue|sales)\s+to\s+date)",
                re.I,
            ),
            """
            WITH monthly AS (
                SELECT strftime('%Y-%m', o.order_date) AS month,
                       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                WHERE o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'
                GROUP BY month
            )
            SELECT month,
                   revenue,
                   ROUND(
                       SUM(revenue) OVER (
                           ORDER BY month
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                       ), 2
                   ) AS cumulative_revenue
            FROM monthly
            ORDER BY month
            """,
        ),
        # 7-day moving average of daily revenue: the smoothed daily trend.
        # Daily revenue is noisy (a handful of orders per day), so the
        # trailing average is what makes the direction readable. Three
        # idioms appear here and nowhere else in the catalog:
        #
        #   * A *recursive CTE* (``calendar``) generates one row per
        #     calendar day from the first order date to the last. It is
        #     needed for correctness, not decoration: a "7-day" average
        #     computed with ROWS over only the days that appear in the
        #     orders table would silently widen whenever a day had no
        #     orders — the frame counts rows, not days, so missing days
        #     make "6 PRECEDING" reach further back than a week. Anchoring
        #     the spine to MIN/MAX(order_date) keeps the result
        #     reproducible from the data alone, like the other
        #     data-anchored rules.
        #   * A *LEFT JOIN* from the spine to the per-day revenue, with
        #     COALESCE(revenue, 0) filling the gaps. An inner join would
        #     drop the zero-revenue days and reintroduce exactly the bug
        #     the spine exists to fix; a day with no orders contributes
        #     0 to the average, which is the honest reading.
        #   * A *bounded* window frame: ROWS BETWEEN 6 PRECEDING AND
        #     CURRENT ROW is a sliding 7-day window, in contrast to the
        #     cumulative rule's UNBOUNDED PRECEDING frame (which only ever
        #     grows) and the LAG rules (which look at a single prior row).
        #     Because the spine is gap-free, rows and days coincide and
        #     the frame really is one week.
        #
        # The first six rows average over fewer than seven days (the
        # window is truncated at the start of the data); SQL window
        # frames do this by construction and reporting a partial-window
        # average is the standard convention for a leading edge. The
        # matcher owns the moving/rolling/trailing-average and "smoothed"
        # vocabulary, which no other rule uses, so it neither shadows nor
        # is shadowed by the AOV or cumulative-revenue rules.
        #
        # The SQL computes one window (seven days) over one series (daily
        # revenue, all dates), so ``_WEEK_WINDOW_ONLY`` declines a question
        # naming any other window, a coarser series, or a period. "Weekly" is
        # allowed between "rolling" and "average" because "a rolling weekly
        # average" *is* the 7-day window.
        (
            re.compile(
                _WEEK_WINDOW_ONLY
                + r".*(?:"
                r"(moving|rolling|trailing)\s+(weekly\s+)?(average|avg|mean)|"
                r"\b(7|seven)[-\s]?day\s+(average|avg|mean)|"
                r"smoothed\s+(daily\s+)?(revenue|sales)"
                r")",
                re.I,
            ),
            """
            WITH RECURSIVE calendar(day) AS (
                SELECT (SELECT MIN(order_date) FROM orders)
                UNION ALL
                SELECT date(day, '+1 day')
                FROM calendar
                WHERE day < (SELECT MAX(order_date) FROM orders)
            ),
            daily AS (
                SELECT o.order_date AS day,
                       SUM(oi.quantity * oi.unit_price) AS revenue
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.order_date
            )
            SELECT c.day,
                   ROUND(COALESCE(d.revenue, 0), 2) AS revenue,
                   ROUND(
                       AVG(COALESCE(d.revenue, 0)) OVER (
                           ORDER BY c.day
                           ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
                       ), 2
                   ) AS avg_7day_revenue
            FROM calendar c
            LEFT JOIN daily d ON d.day = c.day
            ORDER BY c.day
            """,
        ),
        # The single highest-spending customer within each region: the classic
        # "greatest-N-per-group" (top-1-per-partition) problem. A first CTE
        # totals each customer's spend and carries their region; the second
        # ranks customers *inside* each region with
        # ROW_NUMBER() OVER (PARTITION BY region ORDER BY total_spent DESC);
        # the outer query then keeps only rank 1 per region. PARTITION BY
        # restarts the numbering for every region, which is what makes this a
        # per-group ranking rather than one global ranking -- distinct from
        # the other window rules here (LAG for month-over-month, SUM() OVER ()
        # for category share), neither of which partitions. customer_id is a
        # deterministic tiebreaker in the ORDER BY so ties resolve the same
        # way on every run. This rule requires a per-region phrase together
        # with a superlative about customer spend, and is registered ahead of
        # the plain "top 5 customers by spend" rule below so a per-region
        # question is not shadowed by the global top-spenders rule.
        #
        # The first two alternatives key on a top/best/highest word next to
        # "customer". The third exists because that vocabulary is not the only
        # way to ask: "for every region, which customer spent the most?" says
        # the same thing with "spent ... most" and no superlative adjective,
        # and used to fall through to the global top-spenders rule below --
        # which answered it with one overall ranking, silently dropping the
        # per-region grouping. Requiring "each/every/per region" *and*
        # "customer" *and* "spent/spend/spending" *and* "most" keeps the
        # branch narrow enough not to reclaim the global rule's questions,
        # none of which mention a region.
        (
            re.compile(
                r"(top|best|highest)[-\s]*(spending|spender)?\s*customers?.*"
                r"(in|per|by|within|for)\s+(each\s+)?region|"
                r"region.*(top|best|highest)[-\s]*(spending|spender)?\s*customers?|"
                r"(?:each|every|per)\s+regions?\b.*\bcustomers?\b.*\bspen[dt]"
                r"(?:ing|s)?\b.*\bmost\b|"
                r"\bcustomers?\b.*\bspen[dt](?:ing|s)?\b.*\bmost\b.*"
                r"(?:in|per|within|for)\s+(?:each|every)\s+regions?\b",
                re.I,
            ),
            """
            WITH customer_spend AS (
                SELECT c.id AS customer_id,
                       c.name AS name,
                       c.region AS region,
                       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_spent
                FROM customers c
                JOIN orders o ON o.customer_id = c.id
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY c.id
            ),
            ranked AS (
                SELECT region,
                       name,
                       total_spent,
                       ROW_NUMBER() OVER (
                           PARTITION BY region
                           ORDER BY total_spent DESC, customer_id
                       ) AS rn
                FROM customer_spend
            )
            SELECT region, name, total_spent
            FROM ranked
            WHERE rn = 1
            ORDER BY region
            """,
        ),
        # Segment customers into spend quartiles (four equal-sized tiers by
        # lifetime spend). A first CTE totals each customer's spend; the
        # second assigns a quartile with NTILE(4) OVER (ORDER BY total_spent
        # DESC, customer_id) -- NTILE splits the ordered rows into four
        # groups as equal in size as possible, so quartile 1 is the
        # top-spending 25% of customers and quartile 4 the bottom 25%. The
        # outer query then rolls each quartile up into a one-row summary
        # (customer count, total and average spend). It differs from the
        # ROW_NUMBER top-per-region rule (which ranks every row to pick a
        # single winner) in that NTILE only needs the bucket number, not a
        # full ranking; the RFM rule below is the only other NTILE user, and
        # it buckets on three measures rather than one. customer_id is a
        # deterministic tiebreaker so tied spends fall on the same side of a
        # bucket boundary on every run. The matcher requires a quartile/tier
        # or "segment customers by spend" phrasing, so it does not shadow the
        # plain top-spenders rule below it, and its "quartile" wording will
        # not collide with the "revenue by quarter" rule.
        (
            re.compile(
                r"\bquartiles?\b|"
                r"(spend|spending)\s+tiers?|"
                r"segment\s+customers?\b.*\b(spend|spending|value|revenue)",
                re.I,
            ),
            """
            WITH customer_spend AS (
                SELECT c.id AS customer_id,
                       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_spent
                FROM customers c
                JOIN orders o ON o.customer_id = c.id
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY c.id
            ),
            bucketed AS (
                SELECT customer_id,
                       total_spent,
                       NTILE(4) OVER (ORDER BY total_spent DESC, customer_id)
                           AS quartile
                FROM customer_spend
            )
            SELECT quartile,
                   COUNT(*) AS customers,
                   ROUND(SUM(total_spent), 2) AS total_spent,
                   ROUND(AVG(total_spent), 2) AS avg_spent
            FROM bucketed
            GROUP BY quartile
            ORDER BY quartile
            """,
        ),
        # Revenue concentration (Pareto / "80-20") across the customer base:
        # customers are ranked by lifetime revenue and split into five equal
        # groups with NTILE(5), then each quintile reports its revenue, its
        # share of total revenue, and the *cumulative* share through that
        # quintile. Reading down the last column answers the question the
        # quintiles exist for -- "what share of revenue comes from the top
        # 20% / 40% / ... of customers" -- in one pass.
        #
        # It shares NTILE with the spend-quartiles rule above but answers a
        # different question: quartiles report each tier's own spend (how
        # much a tier is worth), while this reports each tier's share of the
        # whole (how concentrated the business is). Concentration is the
        # question a running share answers and a per-bucket total does not,
        # which is why the cumulative column is here and not there.
        #
        # Two window functions over the same pre-aggregated CTE keep the
        # arithmetic readable: SUM(revenue) OVER () is the grand total (the
        # denominator for both percentages), and the same sum with an
        # explicit ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW frame,
        # ordered by quintile, is the running numerator. Aggregating into
        # ``per_quintile`` first means neither window has to nest an
        # aggregate inside itself.
        #
        # customer_id breaks ties in the NTILE ordering so two customers with
        # identical revenue always fall on the same side of a bucket boundary
        # across runs. The matcher owns the pareto / 80-20 / concentration /
        # quintile vocabulary, which no other rule uses -- note "quintile"
        # is deliberately distinct from the quartiles rule's "quartile".
        #
        # The adjective "concentrated" is matched as well as the noun
        # "concentration", because the natural phrasing of this question is
        # predicative ("how concentrated is revenue among our biggest
        # customers?") and puts the adjective before its subject, which the
        # two noun alternatives above cannot reach. Both orders are spelled
        # out rather than using a lookaround, and both are anchored to a
        # revenue word so a bare "concentrated" cannot pull in an unrelated
        # question. This ordering matters: the top-5-customers rule below
        # also accepts "biggest customers", so if this rule did not claim the
        # predicative phrasing first, that question would route to a plain
        # top-5 list and answer a different question than the one asked.
        (
            re.compile(
                r"\bpareto\b|"
                r"\b80[/\-\s]?20\b|"
                r"(revenue|sales|spend(?:ing)?)\s+concentration|"
                r"concentration\s+of\s+(revenue|sales|spend(?:ing)?)|"
                r"\bconcentrated\b[^?]*\b(?:revenue|sales|spend(?:ing)?)\b|"
                r"\b(?:revenue|sales|spend(?:ing)?)\b[^?]*\bconcentrated\b|"
                r"top\s*20\s*%|"
                r"\bquintiles?\b",
                re.I,
            ),
            """
            WITH customer_revenue AS (
                SELECT o.customer_id AS customer_id,
                       SUM(oi.quantity * oi.unit_price) AS revenue
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.customer_id
            ),
            ranked AS (
                SELECT revenue,
                       NTILE(5) OVER (ORDER BY revenue DESC, customer_id)
                           AS quintile
                FROM customer_revenue
            ),
            per_quintile AS (
                SELECT quintile,
                       COUNT(*) AS customers,
                       SUM(revenue) AS revenue
                FROM ranked
                GROUP BY quintile
            )
            SELECT quintile,
                   customers,
                   ROUND(revenue, 2) AS revenue,
                   ROUND(100.0 * revenue / SUM(revenue) OVER (), 2)
                       AS revenue_share_pct,
                   ROUND(
                       100.0 * SUM(revenue) OVER (
                           ORDER BY quintile
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                       ) / SUM(revenue) OVER (),
                       2
                   ) AS cumulative_share_pct
            FROM per_quintile
            ORDER BY quintile
            """,
        ),
        # RFM segmentation: score every buying customer on the three classic
        # customer-value dimensions at once -- Recency (how long since their
        # last order), Frequency (how many orders), Monetary (how much they
        # spent) -- and label them with the combined RFM cell. Two other rules
        # already look at one of these lenses in isolation: the at-risk rule
        # is recency-only (a filter), and the spend-quartile rule is
        # monetary-only (four buckets). This rule is what composes them, and
        # the composition is the point: a customer can be a heavy spender and
        # still be lapsing, which neither single-lens rule can express.
        #
        # ``customer_rfm`` reduces the order history to one row per customer
        # holding all three raw measures. Recency is measured against the
        # dataset's own MAX(order_date) rather than wall-clock today(), for
        # the same reproducibility reason as the at-risk and last-30-days
        # rules -- anchoring to the data keeps the answer stable for anyone
        # who clones the repo. julianday() is the right function here (unlike
        # in the cohort rule, which needs whole *months*) because recency is
        # naturally counted in days, and CAST(... AS INTEGER) truncates the
        # half-day artifact of differencing two date-only julian values.
        # COUNT(DISTINCT o.id) is required rather than COUNT(*): the join to
        # order_items multiplies each order by its line count, so COUNT(*)
        # would measure items and silently inflate Frequency.
        #
        # ``scored`` then buckets each measure into fifths with NTILE(5).
        # The three window functions deliberately do not sort the same way:
        # Frequency and Monetary are ordered ASC so that more is better and
        # 5 is the best score, while Recency is ordered DESC because for
        # recency a *smaller* number is better -- the largest gap since the
        # last order lands in bucket 1. Getting that inversion wrong is the
        # classic RFM bug, and it is invisible in the output because the
        # scores still look plausible. customer_id is a tiebreaker in every
        # window so customers with identical measures fall on the same side
        # of a bucket boundary on every run. The scores cannot be
        # concatenated in the same SELECT that computes them (a window
        # function's result is not addressable by alias in its own select
        # list), which is why ``scored`` is a separate CTE and ``rfm_cell``
        # is built in the outer query.
        #
        # The INNER JOIN means only customers who have ordered are scored: an
        # RFM cell is undefined for someone with no recency and no frequency,
        # and treating them as the worst-scoring segment would mix
        # acquisition into a retention metric. The matcher owns the RFM
        # acronym and the "recency, frequency, monetary" phrasing, which no
        # other rule keys on.
        (
            re.compile(
                r"\brfm\b|"
                r"recency\s*,?\s*(and\s+)?frequency|"
                r"frequency\s*,?\s*(and\s+)?monetary",
                re.I,
            ),
            """
            WITH customer_rfm AS (
                SELECT o.customer_id AS customer_id,
                       CAST(
                           julianday((SELECT MAX(order_date) FROM orders))
                           - julianday(MAX(o.order_date)) AS INTEGER
                       ) AS recency_days,
                       COUNT(DISTINCT o.id) AS frequency,
                       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS monetary
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.customer_id
            ),
            scored AS (
                SELECT r.customer_id AS customer_id,
                       c.name AS name,
                       r.recency_days AS recency_days,
                       r.frequency AS frequency,
                       r.monetary AS monetary,
                       NTILE(5) OVER (
                           ORDER BY r.recency_days DESC, r.customer_id
                       ) AS r_score,
                       NTILE(5) OVER (
                           ORDER BY r.frequency ASC, r.customer_id
                       ) AS f_score,
                       NTILE(5) OVER (
                           ORDER BY r.monetary ASC, r.customer_id
                       ) AS m_score
                FROM customer_rfm r
                JOIN customers c ON c.id = r.customer_id
            )
            SELECT name,
                   recency_days,
                   frequency,
                   monetary,
                   r_score,
                   f_score,
                   m_score,
                   r_score || f_score || m_score AS rfm_cell
            FROM scored
            ORDER BY monetary DESC, customer_id
            """,
        ),
        # ARPU by customer region: the grouped counterpart of the ARPU rule
        # below, registered ahead of it for the same reason the order-count-by-
        # region rule sits ahead of the order counter -- "revenue per customer
        # by region" contains the phrase the ungrouped ARPU rule keys on, so
        # without this rule it would be answered with one global figure and
        # the region silently dropped.
        #
        # Two lookaheads rather than one ordered pattern, because the question
        # arrives in either order ("ARPU by region" / "which region has the
        # highest spend per customer?"): one asserts a per-customer revenue
        # phrase, the other asserts the word "region". Both must hold, and
        # neither fixes where the other sits in the sentence.
        #
        # The shape is the ARPU rule's: roll spend up to one row per customer
        # first, then average those totals, so the figure is revenue per
        # *customer* and not per order line. Only customers who have ordered
        # are counted (the INNER JOIN), the same "per paying customer"
        # definition as the ungrouped rule, so the regional numbers are
        # directly comparable with the global one. paying_customers is shown
        # beside the average because a regional mean over a handful of buyers
        # is weaker evidence than one over dozens.
        (
            re.compile(
                r"\A(?=.*(?:\barpu\b"
                r"|(?:revenue|spend|sales)\s+per\s+customer"
                r"|per[- ]customer\s+(?:revenue|spend|sales)"
                r"|(?:average|avg|mean).*(?:revenue|spend|sales).*per\s+customer))"
                r"(?=.*\bregions?\b)",
                re.I,
            ),
            """
            WITH customer_revenue AS (
                SELECT o.customer_id AS customer_id,
                       SUM(oi.quantity * oi.unit_price) AS revenue
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.customer_id
            )
            SELECT c.region AS region,
                   COUNT(*) AS paying_customers,
                   ROUND(SUM(cr.revenue), 2) AS total_revenue,
                   ROUND(AVG(cr.revenue), 2) AS avg_revenue_per_customer
            FROM customer_revenue cr
            JOIN customers c ON c.id = cr.customer_id
            GROUP BY c.region
            ORDER BY avg_revenue_per_customer DESC, region
            """,
        ),
        # Average revenue per customer (ARPU): mean lifetime spend per paying
        # customer. A first CTE rolls the money up to one row per customer
        # (their total spend); the outer query then AVGs those per-customer
        # totals. The per-customer rollup is essential and is the whole point
        # of this rule: ARPU divides revenue by *customers*, whereas average
        # order value (AOV) divides the same revenue by *orders* -- so on data
        # where customers place several orders each, ARPU is many times larger
        # than AOV, and averaging the raw order-item rows would give neither.
        # The denominator is customers who have actually ordered (the INNER
        # JOIN drops never-buyers), which is the standard "per paying customer"
        # definition and is reproducible from the data alone. The matcher owns
        # the "per customer" revenue/spend phrasings and the ARPU acronym,
        # which no other rule keys on; it is registered ahead of the broad
        # "total revenue" and top-spenders rules so a per-customer question is
        # not shadowed by them.
        (
            # Guarded by _WHOLE_TABLE_ONLY: one figure for every customer, so
            # "which category has the highest revenue per customer?" is not a
            # question it can answer. The alternation is wrapped in a group so
            # the lookahead applies to all four alternatives, not just the
            # first.
            #
            # Guarded by _UNSCOPED_ONLY and _UNGROUPED_EXCEPT_PER_CUSTOMER for
            # the same reason: the SQL has no date filter and no GROUP BY, so
            # "... in 2023" or "... by category" would otherwise come back as
            # the all-time, all-customer figure. The plain _UNGROUPED_ONLY
            # guard would also decline this rule's own "per customer".
            re.compile(
                _UNSCOPED_ONLY
                + _UNGROUPED_EXCEPT_PER_CUSTOMER
                + _WHOLE_TABLE_ONLY
                + r".*(?:\barpu\b|"
                r"(average|avg|mean).*(revenue|spend|sales).*per\s+customer|"
                r"(revenue|spend|sales)\s+per\s+customer|"
                r"per[- ]customer\s+(revenue|spend|sales))",
                re.I,
            ),
            """
            WITH customer_revenue AS (
                SELECT o.customer_id AS customer_id,
                       SUM(oi.quantity * oi.unit_price) AS revenue
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.customer_id
            )
            SELECT COUNT(*) AS paying_customers,
                   ROUND(SUM(revenue), 2) AS total_revenue,
                   ROUND(AVG(revenue), 2) AS avg_revenue_per_customer
            FROM customer_revenue
            """,
        ),
        # Most frequent customers -- ranked by how many orders they placed,
        # not by how much they spent. The two leaderboards differ: a customer
        # with many small orders tops this one and can miss the spend top 5,
        # and "frequency" is the F in RFM, which retention work asks about
        # directly. Before this rule existed, "top customers by number of
        # orders" fell through to the spend leaderboard below (its
        # ``top ... customers`` alternative matched first) and came back as a
        # spend ranking under a correct-looking label, so this rule is
        # registered ahead of it.
        #
        # Order counts tie heavily (seven customers share 13 orders in the
        # sample data), so the cut-off is a rank, not a row count: RANK()
        # numbers the customers, and ``WHERE order_rank <= 10`` keeps every
        # customer tied at the boundary. ``LIMIT 10`` would instead drop part
        # of a tie by customer id, presenting an arbitrary choice as a
        # ranking. The result can therefore exceed ten rows; that is the
        # honest answer when the tenth place is shared.
        #
        # COUNT(*) is taken over orders only, before revenue is joined in --
        # a join to order_items first would count line items as orders. The
        # EXISTS filter keeps an order with no items out of both columns, so
        # orders and revenue describe the same set.
        #
        # Guards: _DESCENDING_ONLY declines "fewest orders" (this SQL ranks
        # the top), _UNSCOPED_ONLY declines "most orders in 2024" (it has no
        # date filter), and _UNGROUPED_ONLY declines "most orders in each
        # region" (it ranks the whole customer base, not within a region).
        (
            re.compile(
                _UNSCOPED_ONLY
                + _DESCENDING_ONLY
                + _UNGROUPED_ONLY
                + r".*(?:\bcustomers?\b[^?]*\bmost\s+orders\b"
                r"|\bmost\s+frequent\s+(?:customers?|buyers?|shoppers?)\b"
                r"|\bcustomers?\b[^?]*\b(?:order|buy|shop|purchase)(?:s|ed)?\s+"
                r"(?:the\s+)?most\s+(?:often|frequently)\b"
                r"|\bcustomers?\b[^?]*\bby\s+(?:(?:the\s+)?number\s+of\s+orders"
                r"|order\s+(?:count|volume|frequency))\b)",
                re.I,
            ),
            """
            WITH order_counts AS (
                SELECT o.customer_id AS customer_id,
                       COUNT(*) AS orders
                FROM orders o
                WHERE EXISTS (
                    SELECT 1 FROM order_items oi WHERE oi.order_id = o.id
                )
                GROUP BY o.customer_id
            ),
            ranked AS (
                SELECT customer_id,
                       orders,
                       RANK() OVER (ORDER BY orders DESC) AS order_rank
                FROM order_counts
            )
            SELECT c.id AS customer_id,
                   c.name AS customer,
                   c.region,
                   r.orders,
                   ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue,
                   r.order_rank
            FROM ranked r
            JOIN customers c ON c.id = r.customer_id
            JOIN orders o ON o.customer_id = c.id
            JOIN order_items oi ON oi.order_id = o.id
            WHERE r.order_rank <= 10
            GROUP BY c.id, c.name, c.region, r.orders, r.order_rank
            ORDER BY r.order_rank, c.id
            """,
        ),
        # Above-average spenders -- every customer whose lifetime spend is
        # higher than the average customer's. This is the customer-level
        # sibling of the above-average-categories rule further down and uses
        # the same idiom: a CTE totals spend per customer, and a scalar
        # subquery over that same CTE supplies the mean the WHERE clause
        # compares against. The mean cannot be taken in the same SELECT as the
        # per-customer SUM (an aggregate of an aggregate), which is why the
        # rollup has to be a named step.
        #
        # "The average customer" means the average *paying* customer: the
        # INNER JOINs drop the customers who never ordered, the same
        # denominator the ARPU rule uses, so the threshold here is the ARPU
        # figure that rule reports. Counting never-buyers as zero would lower
        # the bar and let more customers through; either definition is
        # defensible, and matching ARPU keeps the two answers consistent.
        #
        # The result is a filter, not a leaderboard: no LIMIT, so it returns
        # every qualifying customer (a little under half of them -- spend is
        # right-skewed, so fewer customers sit above the mean than below it).
        # customer_id is returned because names are not unique in the sample
        # data, and above_average_by shows the margin so a customer who clears
        # the bar by a few dollars is not read the same as one who doubles it.
        #
        # Registered ahead of the top-5 leaderboard below: its
        # ``customers ... spent`` alternative used to match "which customers
        # spent more than the average customer?" and answer with the five
        # biggest spenders -- a correctly labelled list that leaves out most of the
        # customers the question asked for.
        #
        # Three positive lookaheads, because the three ingredients arrive in
        # any order: a customer word, a spend word, and an above-type word
        # leading up to "average". The negative lookahead after _UNSCOPED_ONLY
        # declines the neighbouring questions this SQL would answer wrongly:
        # a count or share ("how many customers ..."), an average taken within
        # a group or per order ("... than the average for their region"), and
        # a negation ("did not spend more than average").
        (
            re.compile(
                _UNSCOPED_ONLY
                + r"(?!.*(?:\b(?:how\s+many|number\s+of|count\s+of|percent(?:age)?"
                r"|share|proportion|fraction"
                r"|regions?|regional|categor(?:y|ies)|products?"
                r"|months?|quarters?|years?|weeks?|days?|orders?|baskets?"
                r"|not?|never)\b|n't\b))"
                r"(?=.*\b(?:customers?|buyers?|shoppers?|spenders?)\b)"
                r"(?=.*\b(?:spen[dt](?:s|ing|ers?)?|revenue|lifetime\s+value)\b)"
                r"(?=.*\b(?:above|over|more\s+than|greater\s+than|higher\s+than"
                r"|exceed(?:s|ed|ing)?|beat(?:s|ing)?)[-\s]+(?:the\s+)?"
                r"(?:\w+\s+){0,2}?(?:average|mean)\b)",
                re.I,
            ),
            """
            WITH customer_spend AS (
                SELECT c.id AS customer_id,
                       c.name AS customer,
                       c.region AS region,
                       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_spent
                FROM customers c
                JOIN orders o ON o.customer_id = c.id
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY c.id, c.name, c.region
            )
            SELECT customer_id,
                   customer,
                   region,
                   total_spent,
                   ROUND(
                       total_spent - (SELECT AVG(total_spent) FROM customer_spend), 2
                   ) AS above_average_by
            FROM customer_spend
            WHERE total_spent > (SELECT AVG(total_spent) FROM customer_spend)
            ORDER BY total_spent DESC, customer_id
            """,
        ),
        # "Biggest"/"largest customer" is ranked by spend here, not by order
        # count: this schema has no size attribute for a customer, so revenue
        # is the only thing the superlative can mean. The count is left
        # optional ("top customers", "our 5 biggest customers") because the
        # SQL always returns five rows -- a phrasing that names no number
        # still wants a short leaderboard, and answering with five is closer
        # to the intent than declining.
        #
        # Deliberately *not* matched: a superlative next to a region or a
        # percentage. Both belong to earlier rules -- top-spender-per-region
        # and the Pareto/concentration rule -- and first-match resolution is
        # what keeps this broad phrasing from stealing them.
        #
        # The _DESCENDING_ONLY prefix declines "which customers spent the
        # least?": ``customers?.*spent`` would otherwise match it and return
        # the five biggest spenders under a correct-looking label. The
        # _UNSCOPED_ONLY prefix declines "which customers spent the most in
        # 2023?", which used to return the all-time leaderboard: the SQL has
        # no date filter, so the year was silently dropped.
        #
        # The inline lookahead declines a comparison against a threshold:
        # "which customers spent less than the average?" and "which customers
        # spent over $1000?" both contain ``customers ... spent`` and used to
        # come back as this leaderboard. A ranking has no threshold in it, so
        # any of these words means the question is a filter. The one such
        # filter the catalog implements (above-average spenders) is registered
        # just above and has already matched by the time this rule is tried.
        (
            re.compile(
                _UNSCOPED_ONLY
                + _DESCENDING_ONLY
                + r"(?!.*\b(?:average|avg|mean|median|more\s+than|less\s+than"
                r"|above|below|over|under|exceed(?:s|ed|ing)?)\b)"
                r".*(?:customers?\b.*\bspent|"
                r"\b(?:top|biggest|largest|highest[-\s]?spending)\s+"
                r"(?:\d+\s+|five\s+)?customers?\b)",
                re.I,
            ),
            """
            SELECT c.name,
                   ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_spent
            FROM customers c
            JOIN orders o ON o.customer_id = c.id
            JOIN order_items oi ON oi.order_id = o.id
            GROUP BY c.id
            ORDER BY total_spent DESC
            LIMIT 5
            """,
        ),
        # Revenue broken out by two dimensions at once: customer region and
        # product category. This is the only rule that groups by two columns,
        # and it needs all four tables -- customers (region) -> orders ->
        # order_items (the money) -> products (category) -- so the region and
        # category labels meet on the same order-item rows. The matcher
        # requires BOTH "region" and "category" words and is registered ahead
        # of the single-dimension "revenue by region" and "revenue by
        # category" rules so a combined question is not shadowed by whichever
        # one-dimension rule would otherwise match first.
        (
            re.compile(
                r"(revenue|sales).*(region.*categor|categor.*region)|"
                r"(region.*categor|categor.*region).*(revenue|sales)",
                re.I,
            ),
            """
            SELECT c.region,
                   p.category,
                   ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
            FROM customers c
            JOIN orders o ON o.customer_id = c.id
            JOIN order_items oi ON oi.order_id = o.id
            JOIN products p ON p.id = oi.product_id
            GROUP BY c.region, p.category
            ORDER BY c.region, revenue DESC
            """,
        ),
        # Products priced above the average price of their own category. This
        # is a question about the catalog, not about sales: it reads only the
        # products table, so a product that has never sold still appears.
        #
        # The comparison is *per row against a group statistic*, which is the
        # one shape the catalog has not used yet. The category rule below
        # compares a group total to the mean of all group totals (a scalar
        # subquery); here every product is compared to the mean of *its own*
        # group, so the threshold differs from row to row. The derived table
        # ``avg_by_category`` computes one mean per category and the JOIN on
        # category hands each product the mean it must beat. A single global
        # AVG(price) would answer a different question ("pricier than the
        # average product") and would flag every Electronics item simply
        # because that category is expensive.
        #
        # ``premium`` is price minus the category mean, ordered descending
        # within each category, so the biggest outlier leads its group. The
        # comparison uses the unrounded mean; only the displayed columns are
        # rounded, so a product 0.001 above the mean is not dropped by
        # rounding noise.
        #
        # The matcher uses lookaheads because the sentence can be ordered
        # many ways ("priced above their category average", "cost more than
        # the average in their category"). It needs a product word, a price
        # word, an above-type word, an average word and a category word, all
        # present. The price word is what keeps it apart from the
        # above-average-revenue rule below, which has no price vocabulary, and
        # that rule stays registered after this one so neither shadows the
        # other.
        (
            re.compile(
                r"\A(?=.*\bproducts?\b)"
                r"(?=.*\b(?:price[ds]?|pricier|expensive|costs?|costly)\b)"
                r"(?=.*\b(?:above|over|higher|greater|more|exceeds?)\b)"
                r"(?=.*\b(?:average|avg|mean)\b)"
                r"(?=.*\bcategor(?:y|ies)\b)",
                re.I,
            ),
            """
            SELECT p.category AS category,
                   p.name AS name,
                   p.price AS price,
                   ROUND(a.avg_price, 2) AS category_avg_price,
                   ROUND(p.price - a.avg_price, 2) AS premium
            FROM products p
            JOIN (
                SELECT category, AVG(price) AS avg_price
                FROM products
                GROUP BY category
            ) a ON a.category = p.category
            WHERE p.price > a.avg_price
            ORDER BY p.category, premium DESC, p.name
            """,
        ),
        # Categories whose revenue is above the average category revenue.
        # A first CTE totals each category's revenue; the outer query then
        # keeps only the categories whose revenue exceeds the mean, obtained
        # with a scalar subquery SELECT AVG(revenue) FROM category_revenue
        # that re-reads the same CTE. This "above-average" filter is a
        # distinct idiom from the window rules here: SUM(revenue) OVER ()
        # (category share) annotates every row with the grand total but keeps
        # all rows, whereas this scalar subquery is used in the WHERE clause
        # to *drop* rows below the mean. The comparison is against the rounded
        # per-category revenue, so the threshold matches the revenue values
        # shown. The matcher requires an above/over-average phrase next to a
        # category word and is registered ahead of both the category-share
        # and the plain "revenue by category" rules so those bare questions
        # are not shadowed.
        (
            re.compile(
                r"categor(y|ies).*(above|over|greater than|more than|beat)"
                r"[-\s]*(the\s+)?average|"
                r"(above|over)[-\s]*average.*categor",
                re.I,
            ),
            """
            WITH category_revenue AS (
                SELECT p.category AS category,
                       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
                FROM products p
                JOIN order_items oi ON oi.product_id = p.id
                GROUP BY p.category
            )
            SELECT category, revenue
            FROM category_revenue
            WHERE revenue > (SELECT AVG(revenue) FROM category_revenue)
            ORDER BY revenue DESC
            """,
        ),
        # Revenue by category with a grand-total row appended -- the shape a
        # report is actually delivered in, where the reader wants the parts
        # and the whole in one table. Postgres and friends would write this
        # as GROUP BY ROLLUP(category), but SQLite has neither ROLLUP nor
        # GROUPING SETS, so the total is produced as a second SELECT over
        # the same CTE and stapled on with UNION ALL. This is the catalog's
        # only *compound* SELECT: every other rule returns rows from a single
        # query, while this one unions two result sets that are at different
        # levels of aggregation.
        #
        # Deriving the total from the CTE rather than re-scanning
        # `order_items` is what guarantees the report foots -- the total is
        # by construction the sum of the rows printed above it, not a second
        # independent measurement that could disagree at the cent. The CTE
        # rounds once, so the outer SUM adds already-rounded figures; the
        # outer ROUND then only mops up binary-float representation error
        # from that addition. The alternative (round only at the end) is
        # marginally more accurate but can print a total a cent away from
        # the sum of its own visible parts, which reads as an arithmetic bug
        # to anyone checking the column by hand.
        #
        # ORDER BY (category = 'Total') exploits SQLite evaluating a boolean
        # as 0 or 1: every real category sorts 0 and the total sorts 1, so
        # the total lands last whatever the revenue ordering does, without
        # carrying a sort-key column through to the output. Revenue DESC
        # then orders the categories themselves. The union is wrapped in a
        # second CTE because SQLite only accepts a bare column name or an
        # ordinal in a compound SELECT's own ORDER BY -- an expression there
        # fails with "1st ORDER BY term does not match any column in the
        # result set". Sorting the union's output as an ordinary table
        # sidesteps that restriction and keeps the sort key out of the
        # result.
        #
        # The matcher requires explicit total/rollup/subtotal vocabulary and
        # is registered ahead of both category rules below, so a plain
        # "revenue by category" still routes to the simple rule and only a
        # question that asks for the total row gets the compound query.
        (
            re.compile(
                r"(grand\s+)?total\s+(row|line)\b|"
                r"\brollup\b|\bsub[-\s]?totals?\b|"
                r"(with|including|include|add|append|plus)\s+"
                r"(a\s+)?(grand\s+)?total\b",
                re.I,
            ),
            """
            WITH category_revenue AS (
                SELECT p.category AS category,
                       SUM(oi.quantity) AS units_sold,
                       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
                FROM products p
                JOIN order_items oi ON oi.product_id = p.id
                GROUP BY p.category
            ),
            report AS (
                SELECT category, units_sold, revenue
                FROM category_revenue
                UNION ALL
                SELECT 'Total', SUM(units_sold), ROUND(SUM(revenue), 2)
                FROM category_revenue
            )
            SELECT category, units_sold, revenue
            FROM report
            ORDER BY (category = 'Total'), revenue DESC
            """,
        ),
        # Category breadth: how many distinct categories each customer has
        # bought from, summarised as a distribution -- one row per breadth
        # value (1..N) with the number and share of customers at that value.
        #
        # This is the per-customer companion to the penetration rule directly
        # below. Penetration asks "how many customers reached each category"
        # (one row per category); breadth asks "how many categories did each
        # customer reach" (one row per breadth level). The same purchase
        # facts cut the other way, and the second cut answers a different
        # decision: penetration says which category is under-sold, breadth
        # says how many customers are single-category shoppers a cross-sell
        # campaign could still reach. On the sample data most customers have
        # bought from all four categories, so the interesting rows are the
        # thin tail at 1-3 -- a reading the distribution makes visible and a
        # single average ("3.8 categories") would hide.
        #
        # Two steps because the question has two levels: the CTE counts
        # distinct categories per customer (COUNT(DISTINCT) so a customer
        # who bought three Electronics items counts once), and the outer
        # query counts customers per count. Customers with no orders are
        # absent by construction -- breadth is undefined for them -- and the
        # share denominator is the CTE's own row count, so the percentages
        # sum to 100 over buyers rather than over the whole customer table.
        #
        # Registered ahead of penetration because "customers ... categories"
        # vocabulary overlaps. The matcher needs "how many categories"
        # (counting categories, not customers), "categories per customer" or
        # the explicit word "breadth", none of which a penetration question
        # ("how many customers bought from each category?") contains.
        (
            re.compile(
                r"\bhow many\s+(?:different\s+|distinct\s+|unique\s+|separate\s+)?"
                r"categor(?:y|ies)\b[^?]*\b(?:customers?|buyers?|shoppers?)\b|"
                r"\bcategor(?:y|ies)\s+(?:per|by)\s+customer\b|"
                r"\bnumber\s+of\s+(?:different\s+|distinct\s+|unique\s+)?"
                r"categor(?:y|ies)\b[^?]*\b(?:customers?|buyers?|shoppers?)\b|"
                r"\bcategory\s+breadth\b|\bbreadth\s+of\s+(?:purchases?|categor(?:y|ies))\b",
                re.I,
            ),
            """
            WITH per_customer AS (
                SELECT o.customer_id AS customer_id,
                       COUNT(DISTINCT p.category) AS categories_bought
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                JOIN products p ON p.id = oi.product_id
                GROUP BY o.customer_id
            )
            SELECT categories_bought,
                   COUNT(*) AS customers,
                   ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM per_customer), 1)
                       AS pct_of_buyers
            FROM per_customer
            GROUP BY categories_bought
            ORDER BY categories_bought
            """,
        ),
        # Category purchase penetration: how many distinct customers bought
        # from each category, and what share of the buyer base that is. This
        # is a *reach* measure, not a value measure -- the complement of the
        # category-share rule directly below, which splits revenue. The two
        # can disagree in the way that matters commercially: a category can
        # take a small slice of revenue while nearly every customer touches
        # it (a cheap, universal add-on), or carry a large slice off a narrow
        # set of buyers (a big-ticket item). Revenue share alone cannot tell
        # those apart, which is why penetration is reported in customers.
        #
        # It is registered ahead of the category-share rule because "what
        # share of customers bought from each category" contains both a
        # share word and a category word, so that rule would otherwise
        # answer it -- with revenue percentages, which look like a valid
        # answer to a question that was about people. The pattern demands a
        # customer word *and* a purchase verb alongside the category word
        # (or the unambiguous "penetration" / "cross-sell" vocabulary), so a
        # question about revenue share still falls through to the rule below.
        # A share whose denominator is named as people -- "percentage of
        # customers", "share of shoppers" -- is also accepted without a
        # purchase verb: "what percentage of customers shop in each category"
        # used no verb from the list and fell through to revenue share.
        #
        # Two details carry the correctness of the metric:
        #
        # * ``category_buyers`` is DISTINCT on (category, customer_id), so a
        #   customer who bought a category twenty times counts once. Without
        #   it COUNT(*) would count order *lines* and the "percentage" could
        #   exceed 100.
        # * The denominator is the number of customers who placed any order,
        #   not COUNT(*) FROM customers. Dividing by the full customer table
        #   would fold never-buying customers into the base and understate
        #   every category's reach -- the question is which of our *buyers*
        #   reach a category, and non-buyers reach none of them by
        #   definition. ``total_buyers`` is returned rather than left
        #   implicit so the denominator is visible in the output and the
        #   percentages can be re-derived from the columns shown.
        #
        # On this synthetic dataset the four categories all land near 96%:
        # orders draw products uniformly, so with 900 orders across 120
        # customers almost everyone eventually touches every category. The
        # spread is real but small; the ``buyers`` column is what carries the
        # ranking here, and a real catalog with niche lines would separate
        # far more.
        (
            re.compile(
                r"\bpenetration\b|"
                r"\b(?:percent(?:age)?|share|proportion|fraction)\s+of\s+"
                r"(?:(?:our|all|the)\s+)?(?:customers|buyers|shoppers)\b"
                r".*\bcategor(?:y|ies)\b|"
                r"cross[-\s]?sell(?:ing)?\b.*categor(?:y|ies)|"
                r"categor(?:y|ies).*\bcross[-\s]?sell(?:ing)?\b|"
                r"\b(?:customers?|buyers?|shoppers?)\b.*"
                r"\b(?:bought|buy|purchased?|ordered|order)\b.*"
                r"\bcategor(?:y|ies)\b",
                re.I,
            ),
            """
            WITH category_buyers AS (
                SELECT DISTINCT p.category AS category,
                       o.customer_id AS customer_id
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                JOIN products p ON p.id = oi.product_id
            ),
            buyer_base AS (
                SELECT COUNT(DISTINCT customer_id) AS buyers
                FROM orders
            )
            SELECT b.category,
                   COUNT(*) AS buyers,
                   (SELECT buyers FROM buyer_base) AS total_buyers,
                   ROUND(
                       100.0 * COUNT(*) / (SELECT buyers FROM buyer_base), 1
                   ) AS penetration_pct
            FROM category_buyers b
            GROUP BY b.category
            ORDER BY penetration_pct DESC, b.category
            """,
        ),
        # Each product's share of its own category's revenue -- the mix
        # *inside* a category, one level below the category-share rule that
        # follows. "How much of all revenue is Office?" and "how much of
        # Office's revenue is the Standing Desk Mat?" have different
        # denominators, and before this rule existed the second was answered
        # with the first: the category-share pattern only looks for a share
        # word and a category word, so "what share of its category's revenue
        # does each product account for?" came back as four category rows,
        # with no product in them at all. The category-share rule now
        # declines a question that names products, so the boundary is held
        # by the two patterns rather than by registration order.
        #
        # The SQL differs from category share in one place that matters: the
        # window is ``SUM(revenue) OVER (PARTITION BY category)`` rather than
        # ``OVER ()``, so each product is divided by its own category's total
        # and the percentages sum to 100 within each category, not across the
        # whole result. Three smaller decisions:
        #
        # * LEFT JOIN from products, with COALESCE to 0, so a product that
        #   never sold is listed at 0% rather than silently missing from its
        #   category's mix. (Every product sells in the sample data, so this
        #   changes nothing today; it is what keeps the answer complete on a
        #   catalog with a dead line.)
        # * The share is computed from unrounded revenue and rounded once at
        #   the end, so rounding cannot accumulate into the percentages.
        # * Grouping is by ``p.id``, not ``p.name``: two products could share
        #   a name, and grouping by name would merge their revenue.
        #
        # The pattern needs a share word, a product word and a category word,
        # and declines a denominator named as units, orders or people ("share
        # of units", "percentage of customers"), which this SQL does not
        # compute. "Product category" is a category, not a product, so a
        # "product" immediately followed by "categor..." does not count. It
        # also declines a superlative ("which product has the largest share
        # of its category?"): that asks for one product, and a full table of
        # twelve rows is not an answer to it.
        # _UNSCOPED_ONLY: the SQL covers every order on record.
        (
            re.compile(
                _UNSCOPED_ONLY
                + r"(?!.*\b(?:units?|quantit(?:y|ies)|orders?|customers?"
                r"|buyers?|shoppers?)\b)"
                r"(?!.*\b(?:largest|biggest|highest|most|top|leading"
                r"|smallest|lowest|least)\b)"
                r"(?=.*\b(?:percent(?:age)?|share|proportion|fraction)\b)"
                r"(?=.*\bproducts?\b(?!\s+categor))"
                r".*\bcategor(?:y|ies)",
                re.I,
            ),
            """
            WITH product_revenue AS (
                SELECT p.category AS category,
                       p.name AS product,
                       COALESCE(SUM(oi.quantity * oi.unit_price), 0) AS revenue
                FROM products p
                LEFT JOIN order_items oi ON oi.product_id = p.id
                GROUP BY p.id, p.category, p.name
            )
            SELECT category,
                   product,
                   ROUND(revenue, 2) AS revenue,
                   ROUND(
                       100.0 * revenue
                           / SUM(revenue) OVER (PARTITION BY category), 2
                   ) AS pct_of_category
            FROM product_revenue
            ORDER BY category, pct_of_category DESC, product
            """,
        ),
        # Each category's revenue as a share (percentage) of total revenue.
        # A CTE first computes per-category revenue; the outer query divides
        # each category by the grand total obtained with SUM(revenue) OVER ()
        # -- a window function with an empty OVER () that sums across every
        # row, i.e. the whole result. The 100.0 literal forces float division
        # so the percentages are not integer-truncated. Requiring a
        # share/percentage word in the matcher, and registering this rule
        # ahead of the plain "revenue by category" rule below, keeps a bare
        # "revenue by category" question routed to that simpler rule.
        #
        # The leading lookahead declines a share whose denominator is named
        # as people ("share of customers", "percentage of buyers"). Those ask
        # for reach, which the penetration rule above answers; this rule
        # would return a table of the same shape -- one percentage per
        # category -- with revenue as the denominator, i.e. the right columns
        # and the wrong meaning. Declining here rather than relying on the
        # penetration rule being registered first means the boundary holds
        # in the pattern itself, so a reorder cannot silently swap the
        # subject of the answer (``tests/test_shadowing.py`` tracks this).
        #
        # The second lookahead declines a question that names products
        # ("each product's share of its category") for the same reason: the
        # product-share rule above answers it, and this rule would drop the
        # product dimension entirely. "Product category" still reaches here.
        (
            re.compile(
                r"\A(?!.*\b(?:percent(?:age)?|share|proportion|fraction)\s+of\s+"
                r"(?:(?:our|all|the)\s+)?(?:customers|buyers|shoppers)\b)"
                r"(?!.*\bproducts?\b(?!\s+categor))"
                r"(?:.*(percent(age)?|share|proportion).*categor|"
                r".*categor.*(percent(age)?|share|proportion))",
                re.I,
            ),
            """
            WITH category_revenue AS (
                SELECT p.category AS category,
                       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
                FROM products p
                JOIN order_items oi ON oi.product_id = p.id
                GROUP BY p.category
            )
            SELECT category,
                   revenue,
                   ROUND(100.0 * revenue / SUM(revenue) OVER (), 2)
                       AS pct_of_total
            FROM category_revenue
            ORDER BY revenue DESC
            """,
        ),
        # Units sold by category -- volume, where the neighbouring rules rank
        # by dollars. A category of cheap goods can lead on units and trail on
        # revenue, so the two answers differ and neither stands in for the
        # other. The pattern requires a unit/quantity word *and* a category
        # dimension, so it does not capture the revenue-by-category rules
        # (no "units") or the best-selling-product rules (no "units sold").
        #
        # SUM(quantity) counts units; COUNT(DISTINCT order_id) counts the
        # orders they arrived in (COUNT(*) would count line items). The share
        # column is divided by the window total, so it sums to 100.
        (
            re.compile(
                r"\b(?:units?|quantit(?:y|ies)|items?)\s+(?:(?:was|were|are|is)\s+)?(?:sold|ordered|purchased)\b"
                r"[^?]*\b(?:by|per|across|in\s+each|for\s+each)\s+categor(?:y|ies)\b"
                r"|\bcategor(?:y|ies)\b[^?]*\b(?:units?|quantit(?:y|ies))\s+"
                r"(?:sold|ordered|purchased)\b",
                re.I,
            ),
            """
            SELECT p.category AS category,
                   SUM(oi.quantity) AS units_sold,
                   COUNT(DISTINCT oi.order_id) AS orders,
                   ROUND(100.0 * SUM(oi.quantity)
                         / SUM(SUM(oi.quantity)) OVER (), 1) AS pct_of_units
            FROM products p
            JOIN order_items oi ON oi.product_id = p.id
            GROUP BY p.category
            ORDER BY units_sold DESC, category
            """,
        ),
        # Guarded by _UNSCOPED_ONLY: the SQL has no date filter, so a
        # period-scoped phrasing ("... in 2023", "... this quarter") would
        # otherwise be answered with the all-time figure. See
        # :data:`_UNSCOPED_ONLY`.
        #
        # It also declines "per customer": "average revenue per customer by
        # category" asks for a ratio, and this SQL returns each category's
        # total. The question used to reach the ungrouped ARPU rule first and
        # was wrong there too; with that rule now declining groupings, this is
        # the next pattern it would land on. No rule computes ARPU by
        # category, so declining is the honest answer.
        (
            re.compile(
                _UNSCOPED_ONLY
                + _TOTALS_ONLY
                + r"(?!.*\bper[\s-]+customers?\b)"
                + r".*(revenue|sales).*(by|per).*(category)",
                re.I,
            ),
            """
            SELECT p.category,
                   ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
            FROM products p
            JOIN order_items oi ON oi.product_id = p.id
            GROUP BY p.category
            ORDER BY revenue DESC
            """,
        ),
        # Weekend vs weekday split: orders, share of orders, revenue and
        # average order value for the two kinds of day. A two-row comparison
        # is what "do we sell more on weekends?" asks for; the day-of-week
        # rule's seven rows answer a different question and leave the reader
        # to add up Saturday and Sunday by hand.
        #
        # Before this rule every weekend phrasing was answered wrongly
        # rather than declined, because nothing recognised "weekend" as a
        # filter: "orders on weekends vs weekdays" fell through to the bare
        # order count, "revenue on weekends vs weekdays" to the day-of-week
        # rule, "average order value on weekends" to the all-orders figure
        # and "revenue from weekend orders" to total revenue. Each returned a
        # plausible number that silently dropped the split.
        #
        # SQLite's strftime('%w') gives Sunday as 0 and Saturday as 6, so
        # IN (0, 6) is the weekend. Per-order totals are computed in a
        # derived table first, for the reason the other order-value rules
        # give: an order's value exists only as an aggregate over its line
        # items, and COUNT(*) and AVG over raw order_items rows would count
        # and weight line items rather than orders. The share of orders uses
        # SUM(COUNT(*)) OVER () so the denominator is the same population the
        # rows are drawn from, rather than a second query that could drift.
        #
        # Weekends are two days in seven, so a weekend share near 28.6% means
        # orders arrive at the same daily rate on both kinds of day; the
        # columns are totals, not per-day rates, and the README says so.
        #
        # Registered ahead of the average-order-value rules, not merely ahead
        # of the day-of-week rule, because the plain AOV rule matches
        # "average order value on weekends vs weekdays" on its own words and
        # would otherwise win. Guards: _UNSCOPED_ONLY and _TOTALS_ONLY as
        # usual ("this weekend" and "last weekend" are periods, so
        # _RELATIVE_PERIOD lists "weekend" as a unit and _UNSCOPED_ONLY
        # declines them here and in every other unscoped rule); a second
        # dimension (region, category, product, customer, month, quarter) is
        # declined because nothing here groups by it; and "which/every/
        # busiest weekend" is declined because those ask about a particular
        # weekend, not the weekend/weekday split. The question must also
        # carry a sales or order word, so a stray "weekend" in an unrelated
        # question does not route here.
        (
            re.compile(
                _UNSCOPED_ONLY
                + _TOTALS_ONLY
                + r"(?!.*\b(?:regions?|categor(?:y|ies)|products?|customers?"
                r"|segments?|tiers?|months?|quarters?)\b)"
                r"(?!.*\b(?:which|what|next|every|each|per|busiest|best|worst"
                r"|top|highest|lowest)\s+weekends?\b)"
                r"(?=.*\b(?:orders?|revenue|sales|sell(?:s|ing)?|sold|purchases?"
                r"|order\s+value|aov)\b)"
                r".*\bweekends?\b",
                re.I,
            ),
            """
            SELECT CASE WHEN CAST(strftime('%w', order_date) AS INTEGER) IN (0, 6)
                        THEN 'Weekend' ELSE 'Weekday' END AS day_type,
                   COUNT(*) AS orders,
                   ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct_of_orders,
                   ROUND(SUM(total), 2) AS revenue,
                   ROUND(AVG(total), 2) AS avg_order_value
            FROM (
                SELECT o.id AS id,
                       o.order_date AS order_date,
                       SUM(oi.quantity * oi.unit_price) AS total
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.id, o.order_date
            )
            GROUP BY day_type
            ORDER BY day_type
            """,
        ),
        # Average order value bucketed by month -- the AOV time-series. Like
        # the other order-value rules, order value is a per-order quantity,
        # so each order's total is computed one level down (in the
        # ``order_totals`` CTE, grouping by order id) before averaging;
        # averaging the raw order_items rows would weight the mean by
        # line-item count rather than by order. The CTE carries each order's
        # month up so the outer query can AVG per month. This differs from
        # the two AOV rules below it: the region rule groups the same
        # per-order totals by customer region, and the plain rule averages
        # them over all orders at once, whereas this one groups them by
        # calendar month to show the trend across the year. The matcher
        # requires a month/over-time phrase and is registered ahead of the
        # plain "average order value" rule so a monthly question is not
        # shadowed by it, while a bare "average order value" still routes to
        # the plain rule.
        (
            re.compile(
                _PINNED_YEAR_ONLY
                + r".*(?:(average|avg).*order value.*"
                r"(by\s+month|per\s+month|each\s+month|monthly|over\s+time)|"
                r"monthly.*(average|avg).*order value)",
                re.I,
            ),
            """
            WITH order_totals AS (
                SELECT o.id AS order_id,
                       strftime('%Y-%m', o.order_date) AS month,
                       SUM(oi.quantity * oi.unit_price) AS order_total
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                WHERE o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'
                GROUP BY o.id
            )
            SELECT month,
                   ROUND(AVG(order_total), 2) AS avg_order_value
            FROM order_totals
            GROUP BY month
            ORDER BY month
            """,
        ),
        # Average order value broken out by customer region. Order value is a
        # per-order quantity, so it must be computed one level down (each
        # order's total in the subquery) before averaging -- averaging the
        # raw order_items rows would weight the mean by line-item count, not
        # by order. The subquery carries customer_id up so the outer query can
        # join to customers for the region label and then AVG per region.
        # Requiring the word "region" and registering this rule ahead of the
        # plain "average order value" rule below keeps a bare "average order
        # value" question routed to that simpler overall rule.
        # Guarded by _UNSCOPED_ONLY: the SQL has no date filter, so a
        # period-scoped phrasing ("... in 2023", "... this quarter") would
        # otherwise be answered with the all-time figure. See
        # :data:`_UNSCOPED_ONLY`.
        (
            re.compile(
                _UNSCOPED_ONLY + r".*(average|avg).*order value.*region", re.I
            ),
            """
            SELECT c.region,
                   ROUND(AVG(order_total), 2) AS avg_order_value
            FROM (
                SELECT o.id AS order_id,
                       o.customer_id AS customer_id,
                       SUM(oi.quantity * oi.unit_price) AS order_total
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.id
            ) t
            JOIN customers c ON c.id = t.customer_id
            GROUP BY c.region
            ORDER BY avg_order_value DESC
            """,
        ),
        # Guarded by _UNSCOPED_ONLY: the SQL has no date filter, so a
        # period-scoped phrasing ("... in 2023", "... this quarter") would
        # otherwise be answered with the all-time figure. See
        # :data:`_UNSCOPED_ONLY`.
        # Guarded by _UNGROUPED_ONLY and _WHOLE_TABLE_ONLY as well: the SQL
        # returns one figure, so "average order value by category" and "which
        # customer has the highest average order value?" would otherwise both
        # be answered with the all-orders average. The by-month and by-region
        # breakdowns have their own rules, registered above this one.
        (
            re.compile(
                _UNSCOPED_ONLY
                + _UNGROUPED_ONLY
                + _WHOLE_TABLE_ONLY
                + r".*(average|avg).*order value",
                re.I,
            ),
            """
            SELECT ROUND(AVG(order_total), 2) AS average_order_value
            FROM (
                SELECT o.id, SUM(oi.quantity * oi.unit_price) AS order_total
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.id
            )
            """,
        ),
        # Median order value: the *middle* order total, which SQLite has no
        # built-in function for. A first CTE rolls each order up to its total
        # (the same per-order rollup the average-order-value rules use); the
        # subquery then walks the totals in ascending order and keeps only the
        # middle row(s) with LIMIT/OFFSET:
        #   OFFSET (COUNT(*) - 1) / 2  skips the bottom half, and
        #   LIMIT  2 - COUNT(*) % 2    takes 1 row when the count is odd and
        #                              2 rows when it is even.
        # AVG over that 1-or-2-row window is the median by definition: the
        # single middle value, or the mean of the two middle values. This is
        # deliberately paired with the average rule rather than replacing it —
        # order totals are right-skewed (a few large orders pull the mean up),
        # so the median is the more representative "typical order" and the gap
        # between the two is itself informative. The matcher requires the word
        # "median", which no other rule uses, so it neither shadows nor is
        # shadowed by the average-order-value rules.
        # The third alternative accepts the inverted "median value of an order"
        # word order. It still needs "median" and an explicit money noun
        # (value/total/amount) before "of ... order", so "median size of an
        # order" -- a units question -- is deliberately not captured.
        # Guarded by _UNSCOPED_ONLY: the SQL has no date filter, so a
        # period-scoped phrasing ("... in 2023", "... this quarter") would
        # otherwise be answered with the all-time figure. See
        # :data:`_UNSCOPED_ONLY`.
        (
            # Also _UNGROUPED_ONLY and _WHOLE_TABLE_ONLY: one median for
            # every order, so "median order value by region" and "which region
            # has the highest median order value?" are declined.
            re.compile(
                _UNSCOPED_ONLY
                + _UNGROUPED_ONLY
                + _WHOLE_TABLE_ONLY
                + r".*(?:median\s+(order\s+(value|total)|basket)|"
                r"order\s+(value|total).*median|"
                r"median\s+(value|total|amount)\s+of\s+(an?|each|the)\s+orders?\b)",
                re.I,
            ),
            """
            WITH order_totals AS (
                SELECT o.id AS order_id,
                       SUM(oi.quantity * oi.unit_price) AS order_total
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.id
            )
            SELECT ROUND(AVG(order_total), 2) AS median_order_value
            FROM (
                SELECT order_total
                FROM order_totals
                ORDER BY order_total
                LIMIT 2 - (SELECT COUNT(*) FROM order_totals) % 2
                OFFSET (SELECT (COUNT(*) - 1) / 2 FROM order_totals)
            )
            """,
        ),
        # Average basket size: the mean number of *units* per order, where an
        # order's unit count is SUM(quantity) across its line items. Like the
        # average-order-value rule above, the per-order rollup happens in the
        # subquery and the AVG is taken over those order totals -- averaging
        # the raw order_items rows instead would weight the mean by how many
        # line items an order has, not by order. This differs from average
        # order value only in the numerator: value sums quantity * unit_price
        # (money), basket size sums quantity (units). The matcher requires an
        # items/units-per-order or basket-size phrase, so it does not shadow
        # the "order value" rule (which owns the "order value" wording) or the
        # broad order/product count rules.
        # "items in an average/typical order" is the same metric with the noun
        # order inverted. The adjective is required: "How many items are in
        # order 42?" names one order, not the mean across all of them.
        # Guarded by _UNSCOPED_ONLY: the SQL has no date filter, so a
        # period-scoped phrasing ("... in 2023", "... this quarter") would
        # otherwise be answered with the all-time figure. See
        # :data:`_UNSCOPED_ONLY`.
        (
            # Also _UNGROUPED_ONLY and _WHOLE_TABLE_ONLY: one mean for
            # every order, so "items per order by category" and "which
            # customer has the most items per order?" are declined. "per
            # order" is not a grouping phrase to _GROUPED, so the rule's own
            # wording still passes.
            re.compile(
                _UNSCOPED_ONLY
                + _UNGROUPED_ONLY
                + _WHOLE_TABLE_ONLY
                + r".*(?:(average|avg|mean)\s+(number\s+of\s+)?(items?|units?)"
                r"\s+per\s+order|"
                r"(items?|units?)\s+per\s+order|"
                r"(items?|units?)\s+(are\s+)?in\s+(an?|the)\s+(average|typical)\s+order\b|"
                r"average\s+basket\s+size|basket\s+size)",
                re.I,
            ),
            """
            SELECT ROUND(AVG(order_units), 2) AS avg_units_per_order
            FROM (
                SELECT o.id AS order_id,
                       SUM(oi.quantity) AS order_units
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.id
            )
            """,
        ),
        # Customers who have never placed an order -- the acquisition-side
        # complement of the at-risk (lapsed) rule further down. That rule
        # joins customers to orders inline, so a customer with no orders at
        # all cannot appear in it; it was scoped that way deliberately
        # ("at-risk" implies a relationship that has gone quiet), which
        # leaves never-buyers as a population the catalog could previously
        # only count in aggregate -- the activation-rate rule reports them
        # per signup cohort -- and never name.
        #
        # This is the catalog's only *anti-join*. Every other rule asks
        # which rows satisfy a condition; this one asks which rows have no
        # match at all. NOT EXISTS states that directly and lets SQLite stop
        # at a customer's first order rather than counting them; the
        # equivalent LEFT JOIN ... WHERE IS NULL form builds the joined rows
        # only to discard them. The gold query in evals/gold.jsonl is
        # written the other way round on purpose, so the two are independent
        # formulations of the same question rather than one query run twice.
        #
        # ``days_since_signup`` is what keeps the list honest. Five names
        # under the heading "never ordered" read as five lost customers, but
        # a signup from last week has not failed to convert -- it has not
        # had the chance yet. The elapsed span is measured against the newest
        # order in the data rather than today(), the same anchor the at-risk
        # rule uses, so the output is reproducible for anyone who clones the
        # repo instead of drifting by a day every day. On the sample data
        # every never-buyer signed up within 90 days of the last order, so
        # not one of them has been dormant long enough to even meet the
        # at-risk rule's own threshold -- a reading that is available from
        # the printed rows and invisible without them.
        #
        # Registered ahead of the broad "how many customers" counter
        # directly below for the usual first-rule-wins reason: "how many
        # customers have never ordered?" would otherwise be answered with
        # the total customer count, a correct-looking number for a different
        # question.
        #
        # The last alternative also answers the "no orders" phrasings
        # ("customers with no orders", "customers without any orders"),
        # which used to decline. They are ambiguous in a way "never" is not:
        # "customers with no orders in the last 90 days" means *lapsed*
        # customers, a different population that the at-risk rule owns. So
        # that alternative -- and only that one -- carries its own guards:
        # _UNSCOPED_ONLY plus a few connectives ("since", "within",
        # "recently", ...) send any time-qualified reading on to the at-risk
        # rule or to a decline, and _UNGROUPED_ONLY declines "...in each
        # region", because this SQL has no grouping to offer. With no window
        # named, "no orders" can only mean none at all, which is exactly what
        # the NOT EXISTS below computes. The "never" alternatives are left
        # unguarded as before: "never" already rules out a window.
        (
            re.compile(
                r"customers?\b[^?]*\bnever\b[^?]*"
                r"\b(?:order(?:ed)?|bought|buy|purchased?)\b|"
                r"\bnever\b[^?]*\b(?:order(?:ed)?|bought|purchased?)\b"
                r"[^?]*\bcustomers?\b|"
                r"\bwho\b[^?]*\b(?:has|have)\s+never\s+"
                r"(?:order(?:ed)?|bought|purchased?)\b|"
                r"\bnever[-\s](?:ordered|bought|purchased)\s+(?:customers?|signups?)\b|"
                + _UNSCOPED_ONLY
                + _UNGROUPED_ONLY
                + _NO_WINDOW_CONNECTIVE
                + r"[^?]*\bcustomers?\b[^?]*\b(?:"
                r"(?:with|having|has|have|had)\s+(?:placed\s+)?(?:no|zero)\s+"
                r"|without\s+(?:any\s+|an?\s+)?"
                r")orders?\b",
                re.I,
            ),
            """
            SELECT c.id AS customer_id,
                   c.name AS name,
                   c.signup_date AS signup_date,
                   CAST(julianday((SELECT MAX(order_date) FROM orders))
                        - julianday(c.signup_date) AS INTEGER) AS days_since_signup
            FROM customers c
            WHERE NOT EXISTS (
                SELECT 1 FROM orders o WHERE o.customer_id = c.id
            )
            ORDER BY c.signup_date, c.id
            """,
        ),
        # Customer headcount by region: the grouped counterpart to the
        # whole-table customer count below, and the reason that rule now
        # carries _UNGROUPED_ONLY. "How many customers are in each region?"
        # used to reach the count rule and come back as one number, so the
        # guard alone would have turned a wrong answer into no answer. This
        # rule is what makes the most natural phrasing of that question an
        # answered one; the guard covers the breakdowns the catalog still
        # cannot compute.
        #
        # Registered immediately ahead of the count rule rather than beside
        # the other region rules further down, because adjacency is what
        # makes the pair legible: the guard on one and the existence of the
        # other are a single decision, and splitting them across 300 lines
        # would leave each looking arbitrary.
        #
        # The share column is carried because a headcount split four ways is
        # read as a distribution — "is the West underweight?" — and doing
        # that arithmetic by eye against a total the table does not show is
        # exactly the step this tool exists to remove. The denominator is a
        # scalar subquery over the whole table, not SUM(COUNT(*)) OVER (),
        # so the percentages stay against total customers even if a WHERE
        # clause is later added to the outer query.
        #
        # ORDER BY breaks ties on region: four regions of 120 customers make
        # an exact tie ordinary, and an unordered tie would make the row
        # order — and so the eval's row-for-row comparison — depend on
        # SQLite's grouping order rather than on the data.
        (
            re.compile(
                r"\b(?:how many|number of|count of)\s+(?:customers?|users?)\b"
                r"[^?]*\b(?:by|per|across|(?:in|for|within)\s+(?:each|every)"
                r"|each)\s+regions?\b"
                r"|\bcustomers?\s+(?:by|per)\s+regions?\b"
                r"|\bcustomers?\s+counts?\b[^?]*\b(?:by|per)\s+regions?\b"
                r"|\bwhich\s+regions?\b[^?]*"
                r"\b(?:most|fewest|largest|smallest|highest|lowest)\s+"
                r"(?:number\s+of\s+)?customers?\b",
                re.I,
            ),
            """
            SELECT c.region AS region,
                   COUNT(*) AS customer_count,
                   ROUND(
                       100.0 * COUNT(*) / (SELECT COUNT(*) FROM customers), 1
                   ) AS pct_of_customers
            FROM customers c
            GROUP BY c.region
            ORDER BY customer_count DESC, region
            """,
        ),
        # Order counts by customer region: the grouped sibling of "how many
        # orders do we have?". Before this rule the question was *declined* --
        # the plain order counter carries _UNGROUPED_ONLY, so "how many orders
        # per region?" raised NoRuleMatchError instead of returning one total
        # wearing a breakdown's label -- and this makes the breakdown answerable.
        #
        # Region lives on `customers`, not `orders`, so the count goes through
        # the join orders -> customers. It is an inner join on purpose: every
        # order has a customer (foreign key), and a region with no orders has
        # nothing to count, so there is no LEFT JOIN row to preserve here (the
        # signup-quarter rule above needs one; this one does not).
        #
        # COUNT(*) counts orders, not items: joining order_items would repeat
        # each order once per line and inflate every region. The share column
        # divides by a scalar subquery over all orders, so it stays a share of
        # the whole even if a WHERE is later added to the outer query.
        #
        # The word "revenue"/"sales" is not a trigger: "revenue by region" has
        # its own rule and measures money, not order volume. ORDER BY breaks
        # ties on region so the row order is deterministic.
        (
            re.compile(
                r"\b(?:how many|number of|count of)\s+orders?\b"
                r"[^?]*\b(?:by|per|across|(?:in|for|within)\s+(?:each|every)"
                r"|each)\s+regions?\b"
                r"|\bhow many\s+orders\s+did\s+(?:each|every)\s+regions?\b"
                r"|\borders?\s+(?:by|per)\s+regions?\b"
                r"|\border\s+counts?\b[^?]*\b(?:by|per)\s+regions?\b"
                r"|\bwhich\s+regions?\b[^?]*"
                r"\b(?:most|fewest|largest|smallest|highest|lowest)\s+"
                r"(?:number\s+of\s+)?orders\b",
                re.I,
            ),
            """
            SELECT c.region AS region,
                   COUNT(*) AS order_count,
                   ROUND(
                       100.0 * COUNT(*) / (SELECT COUNT(*) FROM orders), 1
                   ) AS pct_of_orders
            FROM orders o
            JOIN customers c ON c.id = o.customer_id
            GROUP BY c.region
            ORDER BY order_count DESC, region
            """,
        ),
        # One-time customers: people who have placed exactly one order. The
        # mirror image of the repeat-customer count further down, and the
        # rule that answers a question which used to be answered wrongly:
        # "how many customers bought only once?" reached the plain customer
        # count below and came back as 120, the size of the whole customer
        # table, instead of the 7 who actually ordered once. Together the two
        # counts partition every customer who has ordered (one-time + repeat
        # = ordering customers); customers who never ordered are in neither,
        # which is why this is not simply "total minus repeat".
        #
        # Counting phrasing is required ("how many", "number of", "count of")
        # because the SQL returns one number: "which customers ordered only
        # once?" asks for a list of names and must decline rather than be
        # answered with a count. _UNSCOPED_ONLY and _UNGROUPED_ONLY apply for
        # the usual reasons -- there is no date filter and no GROUP BY.
        (
            re.compile(
                _UNSCOPED_ONLY
                + _UNGROUPED_ONLY
                + r"(?=.*\b(?:how many|number of|count of)\b)"
                + r".*(?:"
                + r"\b(?:one[-\s]?time|single[-\s]?(?:order|purchase))\s+"
                + r"(?:customers?|buyers?|shoppers?|purchasers?)\b"
                + r"|\b(?:customers?|buyers?|shoppers?)\b.*\b(?:only|just|exactly)\s+"
                + r"(?:once|one\s+(?:order|purchase)|a\s+single\s+(?:order|purchase))\b"
                + r")",
                re.I,
            ),
            """
            SELECT COUNT(*) AS one_time_customers
            FROM (
                SELECT customer_id
                FROM orders
                GROUP BY customer_id
                HAVING COUNT(*) = 1
            )
            """,
        ),
        (
            # Guarded by _UNSCOPED_ONLY: this counts every row in
            # `customers`, so "how many customers churned last month?" is
            # not a question it can answer. Guarded by _UNGROUPED_ONLY for
            # the same reason in the other dimension: it returns one number,
            # so "how many customers are in each category?" is not one
            # either — the region breakdown above is the only grouping of
            # this count the catalog implements. The third lookahead declines
            # any question qualified by purchasing behaviour ("customers who
            # placed an order", "customers who bought only once"): those count
            # a subset of the table, so answering with every row is the same
            # silent over-count. The one-time and repeat counts that *are*
            # implemented have their own rules.
            re.compile(
                _UNSCOPED_ONLY
                + _UNGROUPED_ONLY
                + r"(?!.*\b(?:order(?:ed|s)?|bought|buy(?:s|ing)?|purchas\w*"
                + r"|spen(?:d|t|ding))\b)"
                + r".*how many (?:customers|users)",
                re.I,
            ),
            "SELECT COUNT(*) AS customer_count FROM customers",
        ),
        # The best-selling product (by units) *within each customer region*:
        # the same greatest-N-per-group shape as the per-category rule below,
        # with one structural difference that is the reason this is a rule of
        # its own and not a tweak to that one. Category lives on `products`;
        # region lives on `customers`, so the units must be rolled up through
        # the full chain order_items -> orders -> customers. The first CTE
        # groups by (region, product) rather than by product alone, because a
        # product's units in the East and in the West are different numbers
        # and each region needs its own ranking.
        #
        # Without this rule the question was answered *wrongly*, not declined:
        # "best-selling product in each region" matches none of the
        # per-category rule's words, so it fell through to the global
        # "best selling product" rule and came back as one product with no
        # regional breakdown. The negative lookahead at the front keeps the
        # rule honest about what it computes: it declines "top 3 products per
        # region" (a rank-1 query cannot return three rows), revenue/sales
        # phrasings (this ranks by units, like its category sibling) and the
        # worst-seller phrasings, rather than answer them with a rank-1 units
        # query. What happens to them next is up to the later rules, and since
        # the global best-seller rule gained its _UNGROUPED_ONLY guard every one
        # of them declines: "top 3 products per region" and "best-selling
        # products by region by revenue" both raise NoRuleMatchError instead of
        # coming back as a single catalog-wide product.
        #
        # ROW_NUMBER, not RANK: ties resolve to the smaller product id, so each
        # region yields exactly one row and the output is identical on every
        # run. Registered ahead of both the per-category and the global rule
        # because it requires a region word that neither of them mentions.
        (
            re.compile(
                r"\A(?!.*(?:\btop\s+\d+\b|\b(?:revenue|sales|worst)\b|"
                + _ASCENDING_RANK
                + r")).*(?:(?:best|top)[-\s]*(?:selling\s+)?products?\b[^?]*"
                r"\b(?:in|per|by|within|for|across)\s+(?:each\s+|every\s+)?regions?\b|"
                r"\bregions?\b[^?]*\b(?:best|top)[-\s]*(?:selling\s+)?products?\b)",
                re.I,
            ),
            """
            WITH region_product_units AS (
                SELECT c.region AS region,
                       p.id AS product_id,
                       p.name AS name,
                       SUM(oi.quantity) AS units_sold
                FROM customers c
                JOIN orders o ON o.customer_id = c.id
                JOIN order_items oi ON oi.order_id = o.id
                JOIN products p ON p.id = oi.product_id
                GROUP BY c.region, p.id
            ),
            ranked AS (
                SELECT region,
                       name,
                       units_sold,
                       ROW_NUMBER() OVER (
                           PARTITION BY region
                           ORDER BY units_sold DESC, product_id
                       ) AS rn
                FROM region_product_units
            )
            SELECT region, name, units_sold
            FROM ranked
            WHERE rn = 1
            ORDER BY region
            """,
        ),
        # The best-selling product (by units) *within each category*: another
        # "greatest-N-per-group" ranking, the product-and-category analogue of
        # the top-customer-per-region rule above. A first CTE rolls units up to
        # one row per product, carrying its category; the second ranks products
        # *inside* each category with
        # ROW_NUMBER() OVER (PARTITION BY category ORDER BY units_sold DESC);
        # the outer query keeps only rank 1 per category. PARTITION BY restarts
        # the numbering for every category, which is what turns one global
        # ranking into a per-category one. product_id breaks ties in the
        # ORDER BY so a category whose top two products are level resolves the
        # same way on every run. This rule requires BOTH a best/top product
        # phrase AND a category word, and is registered ahead of the broad
        # "best selling product" rule below so a per-category question is not
        # shadowed by the single-product global ranking.
        (
            re.compile(
                r"(best|top)[-\s]*(selling\s+)?products?.*"
                r"(in|per|by|within|for)\s+(each\s+)?categor(y|ies)|"
                r"categor(y|ies).*(best|top)[-\s]*(selling\s+)?products?",
                re.I,
            ),
            """
            WITH product_units AS (
                SELECT p.category AS category,
                       p.id AS product_id,
                       p.name AS name,
                       SUM(oi.quantity) AS units_sold
                FROM products p
                JOIN order_items oi ON oi.product_id = p.id
                GROUP BY p.id
            ),
            ranked AS (
                SELECT category,
                       name,
                       units_sold,
                       ROW_NUMBER() OVER (
                           PARTITION BY category
                           ORDER BY units_sold DESC, product_id
                       ) AS rn
                FROM product_units
            )
            SELECT category, name, units_sold
            FROM ranked
            WHERE rn = 1
            ORDER BY category
            """,
        ),
        # Guarded by _UNSCOPED_ONLY: the SQL has no date filter, so a
        # period-scoped phrasing ("... in 2023", "... this quarter") would
        # otherwise be answered with the all-time figure. See
        # :data:`_UNSCOPED_ONLY`.
        #
        # Guarded by _UNGROUPED_ONLY as well: the SQL returns one product for
        # the whole catalog, so "best selling product by month" used to come
        # back as that single product with the month dropped. The per-region
        # and per-category winners above are unaffected (they are reached
        # first, and are no longer *only* reached first: this rule now declines
        # their questions outright, so their routing no longer depends on
        # catalog order). Groupings with no rule of their own decline.
        (
            re.compile(
                _UNSCOPED_ONLY + _UNGROUPED_ONLY + r".*(best|top).*selling product",
                re.I,
            ),
            """
            SELECT p.name,
                   SUM(oi.quantity) AS units_sold
            FROM products p
            JOIN order_items oi ON oi.product_id = p.id
            GROUP BY p.id
            ORDER BY units_sold DESC
            LIMIT 1
            """,
        ),
        # "Top products by revenue" ranks products by sales value
        # (quantity * unit_price), which is distinct from the units-sold
        # ranking above: a cheap high-volume item can top units-sold while a
        # pricier item tops revenue. Requiring the word "revenue" keeps this
        # rule from shadowing the best-selling (units) rule.
        #
        # The _DESCENDING_ONLY prefix declines "bottom 5 products by revenue",
        # which ``products?.*by revenue`` used to answer with the top five. The
        # low end has its own rule, directly below. The _UNSCOPED_ONLY prefix
        # declines year- and window-scoped phrasings, for the same reason as
        # the top-customers rule: the ranking is computed over all time.
        (
            re.compile(
                _UNSCOPED_ONLY
                + _DESCENDING_ONLY
                + r".*(?:top.*products?.*revenue|products?.*by revenue|"
                r"highest[- ]revenue products?)",
                re.I,
            ),
            """
            SELECT p.name,
                   ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
            FROM products p
            JOIN order_items oi ON oi.product_id = p.id
            GROUP BY p.id
            ORDER BY revenue DESC
            LIMIT 5
            """,
        ),
        # The five lowest-revenue products: the other end of the leaderboard
        # above, and not simply that query with ASC. The top-N rule can use an
        # inner JOIN because a product with no sales can never rank near the
        # top. At the bottom it is the most important row there is, and an
        # inner JOIN drops it silently, so the list would start at the weakest
        # product that sold *something*. Hence the LEFT JOIN from products and
        # COALESCE(..., 0), which turns "no sales" into a revenue of 0 that
        # sorts first. (Every product in the sample data has sales, so the
        # distinction is pinned by a test on a purpose-built database.)
        #
        # p.id breaks revenue ties so the cut at five is the same on every run.
        # The matcher requires an ascending-rank word *and* revenue/sales, so
        # "worst-selling product" (units) and "least popular product"
        # (undefined) are declined rather than answered by a revenue ranking.
        # It shares no match with the top-N rule: that one's _DESCENDING_ONLY
        # guard rejects every word this one requires. The lookbehind excludes
        # "at least", so "products with at least $1,000 in sales" (a threshold
        # no rule computes) is declined instead of answered with a bottom five.
        (
            re.compile(
                r"(?<!\bat\s)" + _ASCENDING_RANK
                + r"[^?]*\bproducts?\b[^?]*\b(?:revenue|sales)\b|"
                r"\bproducts?\b[^?]*(?<!\bat\s)" + _ASCENDING_RANK
                + r"[^?]*\b(?:revenue|sales)\b|"
                r"\blowest[-\s]revenue\s+products?\b",
                re.I,
            ),
            """
            SELECT p.name,
                   ROUND(COALESCE(SUM(oi.quantity * oi.unit_price), 0), 2) AS revenue
            FROM products p
            LEFT JOIN order_items oi ON oi.product_id = p.id
            GROUP BY p.id
            ORDER BY revenue ASC, p.id
            LIMIT 5
            """,
        ),
        # Products frequently bought together (market-basket / affinity
        # analysis): the pairs of products that co-occur in the most orders.
        # This is the only rule that *self-joins* a table -- order_items to
        # itself on the same order_id -- so each matched row is two line
        # items from one order. The join condition oi1.product_id <
        # oi2.product_id does two jobs at once: it drops the trivial
        # self-pairing of a line item with itself, and it emits each unordered
        # pair {A, B} only once (as A,B, never also B,A), so pairs are not
        # double-counted. COUNT(DISTINCT oi1.order_id) counts *orders*
        # containing both products rather than raw joined rows, which keeps
        # the tally correct even when an order lists the same product on more
        # than one line item. product_a/product_b are added to the ORDER BY
        # after the co-occurrence count so ties resolve the same way on every
        # run. The matcher owns the "bought/purchased together", "market
        # basket", and "product pairs/affinity" phrasings, none of which any
        # other rule uses, so it neither shadows nor is shadowed by the
        # product- or basket-size rules.
        (
            re.compile(
                r"bought\s+together|purchased\s+together|"
                r"market[-\s]basket|product\s+(pairs|affinity)|"
                r"frequently\s+bought",
                re.I,
            ),
            """
            SELECT p1.name AS product_a,
                   p2.name AS product_b,
                   COUNT(DISTINCT oi1.order_id) AS orders_together
            FROM order_items oi1
            JOIN order_items oi2
                 ON oi2.order_id = oi1.order_id
                AND oi1.product_id < oi2.product_id
            JOIN products p1 ON p1.id = oi1.product_id
            JOIN products p2 ON p2.id = oi2.product_id
            GROUP BY p1.name, p2.name
            ORDER BY orders_together DESC, product_a, product_b
            LIMIT 5
            """,
        ),
        # Average customer lifespan: the mean number of days between a
        # customer's first and last order. A first CTE collapses the orders
        # table to one row per customer whose active_days is
        # julianday(MAX(order_date)) - julianday(MIN(order_date)) -- julianday
        # converts each date to a fractional day number so the two can be
        # subtracted, which is how date differences are taken in SQLite (there
        # is no DATEDIFF). This is the only rule that does date arithmetic
        # rather than date *formatting* (the strftime rules bucket by month,
        # quarter, or weekday; this one measures an elapsed span). The outer
        # query then AVGs those per-customer spans -- a nested aggregate: MIN
        # and MAX run per customer inside the CTE, AVG runs across customers
        # outside it, which is why the CTE is needed rather than a single flat
        # query. A customer with exactly one order has first == last and so
        # contributes a span of 0, correctly pulling the average toward the
        # behaviour of one-time buyers. The matcher owns the lifespan/tenure
        # phrasings, which no other rule uses, so it neither shadows nor is
        # shadowed by the customer-count or repeat-customer rules.
        (
            # Guarded by _WHOLE_TABLE_ONLY: one average across every
            # customer, so "which region has the longest customer lifespan?"
            # is declined. The alternation is wrapped so the lookahead covers
            # every alternative.
            re.compile(
                _WHOLE_TABLE_ONLY
                + r".*(?:customer\s+(lifespan|tenure|lifetime)|"
                r"(lifespan|tenure)\s+of\s+(a\s+|the\s+)?customers?|"
                r"how\s+long\s+.*customers?\s+(stay|remain|are)\s+active|"
                r"average\s+(active\s+)?(customer\s+)?lifespan|"
                r"days\s+between\s+(a\s+)?customers?['’]?s?\s+"
                r"first\s+and\s+last\s+order)",
                re.I,
            ),
            """
            WITH customer_span AS (
                SELECT customer_id,
                       julianday(MAX(order_date))
                           - julianday(MIN(order_date)) AS active_days
                FROM orders
                GROUP BY customer_id
            )
            SELECT ROUND(AVG(active_days), 1) AS avg_customer_lifespan_days
            FROM customer_span
            """,
        ),
        # At-risk (lapsed) customers: those who have bought before but whose
        # most recent order is now old -- the "Recency" lens of RFM analysis.
        # A first CTE collapses the orders table to one row per customer
        # carrying MAX(order_date) (their latest order); the outer query then
        # keeps only customers whose latest order predates a cutoff 90 days
        # before the newest order in the data. Two deliberate design choices,
        # noted so they can be defended:
        #   * The cutoff is anchored to the dataset's own MAX(order_date), not
        #     the wall-clock today(), so the answer is reproducible for anyone
        #     who clones the repo -- the same reasoning the "orders in the last
        #     30 days" rule uses. This rule reuses that date(..., '-N day')
        #     idiom but applies it as a per-customer recency filter rather than
        #     a single global count.
        #   * The JOIN to orders is inner, so only customers with at least one
        #     order are considered. A customer who never ordered is an
        #     acquisition question, not a churn one; "at-risk" implies a prior
        #     relationship that has since gone quiet.
        # The matcher owns the churn/lapsed/inactive/at-risk and "customers
        # haven't ordered" phrasings, none of which other rules use, so it
        # neither shadows nor is shadowed by the repeat-customer or
        # recent-orders rules. It is placed ahead of the broad aggregate rules
        # for the same first-rule-wins reason as the other specific rules.
        (
            re.compile(
                r"at[-\s]?risk\s+customers?|"
                r"churn(?:ed|ing)?\s+customers?|"
                r"lapsed\s+customers?|"
                r"inactive\s+customers?|"
                r"customers?\s+(?:who\s+)?"
                r"(?:haven'?t|hasn'?t|have\s+not|has\s+not|not)\s+"
                r"(?:placed\s+an?\s+order|ordered)|"
                r"customers?\b.*\bno\s+orders?\s+in\s+the\s+last",
                re.I,
            ),
            """
            WITH customer_last_order AS (
                SELECT c.id AS customer_id,
                       c.name AS name,
                       MAX(o.order_date) AS last_order_date
                FROM customers c
                JOIN orders o ON o.customer_id = c.id
                GROUP BY c.id
            )
            SELECT customer_id, name, last_order_date
            FROM customer_last_order
            WHERE last_order_date
                  < date((SELECT MAX(order_date) FROM orders), '-90 day')
            ORDER BY last_order_date, customer_id
            """,
        ),
        # Revenue split between orders from *new* customers (their very first
        # order) and *returning* customers (every order after the first) --
        # the standard new-vs-returning revenue attribution. A first CTE rolls
        # each order up to its total, carrying the customer and order date; the
        # second labels every order by whether it is that customer's first with
        # ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date, order_id)
        # == 1 -> 'new', else 'returning'. This reuses the same per-customer
        # ROW_NUMBER idiom as the top-spender-per-region rule but to a different
        # end: that rule *keeps* rank 1 to pick a single winner per group, while
        # this one *labels* rank 1 vs the rest and keeps every order, so the two
        # revenue buckets together sum to total revenue. order_id is a
        # deterministic tiebreaker so two orders a customer placed on the same
        # day resolve the same way on every run (only one can be the 'new' one).
        # The matcher owns the new-vs-returning / first-time-vs-repeat contrast
        # phrasings and is registered ahead of the plain "(repeat|returning)
        # customers" count rule below so a question naming "returning customers"
        # in a revenue-split context is not shadowed by that simpler counter.
        (
            re.compile(
                r"new\s+(?:vs\.?|versus|and|or|&)\s+returning|"
                r"returning\s+(?:vs\.?|versus|and|or|&)\s+new|"
                r"first[-\s]?time\s+(?:vs\.?|versus|and|or|&)\s+(?:returning|repeat)|"
                r"(?:revenue|sales|spend)\s+from\s+new\s+"
                r"(?:and|vs\.?|versus|&)\s+returning",
                re.I,
            ),
            """
            WITH order_totals AS (
                SELECT o.id AS order_id,
                       o.customer_id AS customer_id,
                       o.order_date AS order_date,
                       SUM(oi.quantity * oi.unit_price) AS order_total
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.id
            ),
            classified AS (
                SELECT order_total,
                       CASE
                           WHEN ROW_NUMBER() OVER (
                                    PARTITION BY customer_id
                                    ORDER BY order_date, order_id
                                ) = 1
                           THEN 'new'
                           ELSE 'returning'
                       END AS customer_type
                FROM order_totals
            )
            SELECT customer_type,
                   COUNT(*) AS orders,
                   ROUND(SUM(order_total), 2) AS revenue
            FROM classified
            GROUP BY customer_type
            ORDER BY customer_type
            """,
        ),
        # Repeat purchase rate per product: of the customers who ever bought
        # a product, what share came back and bought it again. This is the
        # product-level counterpart of the whole-business repeat-customer
        # count registered directly below, and it answers a different
        # question -- repeat customers measures whether the *business*
        # retains buyers, this measures whether an *individual product*
        # earns a second purchase, which is what separates a consumable
        # from a one-off (a coffee mug from a standing desk mat).
        #
        # The load-bearing modelling decision is COUNT(DISTINCT o.id): a
        # "repeat" buyer is one who bought the product on two separate
        # *orders*, not one who put two units in a single basket. Counting
        # order_items rows instead would score buying three mugs at once as
        # repeat behavior, which inverts the metric's meaning -- one basket
        # is one purchase decision, and the whole point of the measure is
        # whether the customer made a second one later.
        #
        # The denominator is the product's own buyer base, not the customer
        # table, so the rate is comparable across products with very
        # different reach; ``buyers`` and ``repeat_buyers`` are both
        # returned so the percentage can be re-derived from the printed
        # rows and a rate computed off a thin buyer base is visible as such
        # rather than hidden behind a confident-looking percentage.
        #
        # Registered ahead of the broad "(repeat|returning) customers" rule
        # on purpose. Without this rule, "which products have the most
        # repeat customers?" falls through to that one and is answered with
        # a single business-wide count -- a plausible number that silently
        # drops the product dimension the question was about. The pattern
        # here requires a product/item word, so the plain "how many repeat
        # customers are there?" phrasing still reaches the rule below.
        (
            re.compile(
                r"repeat[-\s]?(?:purchase|buy|buying|order)\s*rate|"
                r"re-?purchase\s*rate|rebuy\s*rate|"
                r"(?:products?|items?)\b.*"
                r"\brepeat\s+(?:buyers?|purchasers?|purchases?|customers?)|"
                r"repeat\s+(?:buyers?|purchasers?|purchases?)\b.*"
                r"\b(?:products?|items?)|"
                r"(?:which|what)\s+products?\b.*"
                r"\b(?:buy|bought|purchase|purchased|order|ordered)\b.*\bagain\b|"
                r"products?\b.*\bbought\s+more\s+than\s+once",
                re.I,
            ),
            """
            WITH product_customer AS (
                SELECT oi.product_id AS product_id,
                       o.customer_id AS customer_id,
                       COUNT(DISTINCT o.id) AS orders_with_product
                FROM order_items oi
                JOIN orders o ON o.id = oi.order_id
                GROUP BY oi.product_id, o.customer_id
            )
            SELECT p.name AS product,
                   COUNT(*) AS buyers,
                   SUM(CASE WHEN pc.orders_with_product > 1 THEN 1 ELSE 0 END)
                       AS repeat_buyers,
                   ROUND(
                       100.0
                       * SUM(CASE WHEN pc.orders_with_product > 1 THEN 1 ELSE 0 END)
                       / COUNT(*),
                       1
                   ) AS repeat_rate_pct
            FROM product_customer pc
            JOIN products p ON p.id = pc.product_id
            GROUP BY p.id
            ORDER BY repeat_rate_pct DESC, product
            """,
        ),
        # Repeat customer rate for the business as a whole: of the customers
        # who have ever ordered, what share came back for a second order.
        # The count directly below answers "how many repeat customers"; this
        # answers "what percentage of customers are repeat customers", which
        # used to fall through to that count on the words "repeat customers"
        # and come back as a bare integer under a question that asked for a
        # share. A count labelled ``repeat_customers`` is a plausible-looking
        # answer, so nothing in the output said the percentage had been
        # dropped -- the same silent substitution the period and grouping
        # guards exist to stop, on a different axis.
        #
        # The denominator is customers who placed at least one order, not the
        # customer table: a signed-up customer who never ordered has had no
        # chance to repeat, and counting them would lower the rate for a
        # reason unrelated to repeat behavior. This matches the base the
        # per-product rule above uses (a product's own buyers) and the one the
        # ARPU rule averages over (paying customers), so the three rates are
        # read against the same population. ``repeat_customers`` and
        # ``buyers`` are returned alongside the percentage so the choice of
        # base is visible in the row and the rate can be re-derived from it.
        #
        # Registered ahead of the count so first-match resolution reaches it,
        # and the count now declines share vocabulary, so the boundary holds
        # from both sides rather than by order alone. The pattern needs a
        # share word *and* a repeat word (or the literal "repeat customer
        # rate"): "what share of customers bought from each category" has
        # the first but not the second and still reaches the penetration
        # rule, while "what percentage of revenue comes from repeat
        # customers" divides revenue, not customers, and is not matched by
        # the "of customers" clause.
        #
        # Guarded by _UNSCOPED_ONLY, _UNGROUPED_ONLY and _WHOLE_TABLE_ONLY:
        # the SQL has no date filter and returns one row, so "repeat rate in
        # 2023", "repeat customer rate by region" and "which region has the
        # highest repeat rate" all decline rather than receive the all-time,
        # all-region figure.
        (
            re.compile(
                _UNSCOPED_ONLY
                + _UNGROUPED_ONLY
                + _WHOLE_TABLE_ONLY
                + r".*(?:"
                r"\brepeat[-\s]?(?:customer|buyer|purchaser)s?\s+"
                r"(?:rate|ratio|percentage|share)\b|"
                r"\b(?:percent(?:age)?|share|proportion|fraction|ratio)\s+of\s+"
                r"(?:(?:our|all|the)\s+)?(?:customers|buyers|shoppers)\b.*"
                r"\b(?:repeat|returning|more\s+than\s+(?:one\s+order|once)"
                r"|second\s+order)\b"
                r")",
                re.I,
            ),
            """
            WITH orders_per_customer AS (
                SELECT customer_id, COUNT(*) AS order_count
                FROM orders
                GROUP BY customer_id
            )
            SELECT SUM(CASE WHEN order_count > 1 THEN 1 ELSE 0 END)
                       AS repeat_customers,
                   COUNT(*) AS buyers,
                   ROUND(
                       100.0
                       * SUM(CASE WHEN order_count > 1 THEN 1 ELSE 0 END)
                       / COUNT(*),
                       1
                   ) AS repeat_rate_pct
            FROM orders_per_customer
            """,
        ),
        (
            # Guarded by _WHOLE_TABLE_ONLY: this is one count, so "which
            # region has the most repeat customers?" is declined. Also
            # declines share vocabulary ("percentage", "share", "rate"), which
            # the repeat-rate rule above answers: without this, a share
            # phrasing that rule's pattern happened not to recognise would
            # fall through here and be answered with a count.
            re.compile(
                r"\A(?!.*\b(?:percent(?:age)?|share|proportion|fraction|rate|ratio)\b)"
                + _WHOLE_TABLE_ONLY
                + r".*(repeat|returning) customers",
                re.I,
            ),
            """
            SELECT COUNT(*) AS repeat_customers
            FROM (
                SELECT customer_id
                FROM orders
                GROUP BY customer_id
                HAVING COUNT(*) > 1
            )
            """,
        ),
        (
            re.compile(r"orders.*last (30|thirty) days", re.I),
            """
            SELECT COUNT(*) AS recent_orders
            FROM orders
            WHERE order_date >= date((SELECT MAX(order_date) FROM orders), '-30 day')
            """,
        ),
        # "per region" is accepted alongside "by region" so this rule takes
        # the same connectors as its sibling revenue-by-category rule, which
        # has always allowed both. The two were inconsistent for no reason
        # other than the order they were written in.
        #
        # The dimension stays the literal word "region" rather than a general
        # ``by \w+``: "show revenue by salesperson" is a precision-guard
        # question precisely because it borrows this rule's vocabulary for a
        # column the schema does not have, and must go unanswered.
        #
        # Guarded by _UNSCOPED_ONLY: the SQL has no date filter, so a
        # period-scoped phrasing ("... in 2023", "... this quarter") would
        # otherwise be answered with the all-time figure. See
        # :data:`_UNSCOPED_ONLY`.
        (
            re.compile(
                _UNSCOPED_ONLY
                + _TOTALS_ONLY
                + r".*(revenue|sales).*\b(?:by|per)\s+regions?\b",
                re.I,
            ),
            """
            SELECT c.region,
                   ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
            FROM customers c
            JOIN orders o ON o.customer_id = c.id
            JOIN order_items oi ON oi.order_id = o.id
            GROUP BY c.region
            ORDER BY revenue DESC
            """,
        ),
        # Order-value distribution -- how the 900 orders spread across fixed
        # dollar bands, as opposed to the single-number answers the average
        # and median order-value rules give. A mean of ~$180 cannot tell a
        # shop of uniform $180 baskets from one of many $20 baskets and a few
        # $900 ones; the band counts can.
        #
        # An order's total exists only as an aggregate, so it is computed once
        # in a CTE (SUM over order_items per order) and then banded. Joining
        # orders to order_items and grouping by band directly would count
        # *item rows*, not orders, and bucket each line by its own value.
        # Orders with no items have no total and are left out, the same way
        # the average and median order-value rules treat them.
        #
        # pct_of_orders is divided by the number of totalled orders, so the
        # column sums to 100. ORDER BY MIN(total) sorts bands by their actual
        # contents (cheapest first) rather than by label text, which would
        # put '$100-$199.99' ahead of '$50-$99.99'.
        #
        # Registered ahead of the price-tier rule only to keep the banding
        # rules together; its vocabulary (distribution/histogram/bands of
        # order value) does not overlap with the average-order-value rules'
        # "average ... order value" or the orders-per-customer rule's
        # "distribution of orders".
        # Guarded by _UNSCOPED_ONLY: the SQL has no date filter, so a
        # period-scoped phrasing ("... in 2023", "... this quarter") would
        # otherwise be answered with the all-time figure. See
        # :data:`_UNSCOPED_ONLY`.
        (
            re.compile(
                _UNSCOPED_ONLY
                + r".*(?:\b(?:distribution|histogram|breakdown|spread)\s+of\s+"
                r"(?:the\s+)?(?:order|basket)\s+(?:values?|totals?|sizes?)\b"
                r"|\b(?:order|basket)\s+(?:values?|totals?|sizes?)\s+"
                r"(?:distribution|histogram|breakdown|bands?|buckets?|brackets?)\b"
                r"|\borders?\s+(?:by|per)\s+(?:order\s+)?(?:value|total|size)\s+"
                r"(?:band|bucket|bracket|range)s?\b"
                r"|\bhow\s+are\s+(?:order|basket)\s+(?:values?|totals?|sizes?)\s+"
                r"distributed\b)",
                re.I,
            ),
            """
            WITH order_totals AS (
                SELECT order_id,
                       SUM(quantity * unit_price) AS total
                FROM order_items
                GROUP BY order_id
            )
            SELECT CASE
                       WHEN total < 50 THEN 'Under $50'
                       WHEN total < 100 THEN '$50-$99.99'
                       WHEN total < 200 THEN '$100-$199.99'
                       WHEN total < 400 THEN '$200-$399.99'
                       ELSE '$400 and up'
                   END AS order_value_band,
                   COUNT(*) AS orders,
                   ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM order_totals), 1)
                       AS pct_of_orders,
                   ROUND(SUM(total), 2) AS revenue
            FROM order_totals
            GROUP BY order_value_band
            ORDER BY MIN(total)
            """,
        ),
        # Revenue by price tier -- fixed-threshold *banding* of a continuous
        # variable: each product falls into Budget / Mid-range / Premium by
        # comparing its price against dollar cutoffs. This is the complement
        # of the NTILE(4) spend-quartile rule: NTILE builds equal-*count*
        # buckets whose boundaries move with the data, while a CASE band has
        # fixed, meaningful boundaries ("under $20") whose *populations*
        # move with the data. An analyst reaches for bands when the
        # thresholds themselves carry business meaning (a pricing strategy,
        # a free-shipping cutoff) and for quantiles when they only need
        # equal-sized cohorts.
        #
        # The tier is derived from p.price (the catalog list price), not
        # oi.unit_price (the transacted price): a product's tier is a
        # property of the product, so it must not straddle tiers if a
        # historical sale happened at a different price. Revenue still sums
        # oi.unit_price, because money earned is a property of the
        # transaction. In the sample DB the two are equal, but keeping the
        # roles distinct is what makes the query correct on data where they
        # are not.
        #
        # SQLite allows GROUP BY on the SELECT alias, so the CASE is not
        # repeated. ORDER BY MIN(p.price) sorts the tiers cheapest-first --
        # by their actual contents rather than alphabetically (which would
        # interleave them: Budget, Mid-range, Premium only sorts correctly
        # by accident of these labels).
        (
            re.compile(
                r"(revenue|sales)\b.*\bprice\s+(tier|band|bracket)s?|"
                r"\bprice\s+(tier|band|bracket)s?\b.*\b(revenue|sales)|"
                r"by\s+price\s+(tier|band|bracket)s?",
                re.I,
            ),
            """
            SELECT CASE
                       WHEN p.price < 20 THEN 'Budget (under $20)'
                       WHEN p.price < 40 THEN 'Mid-range ($20-$39.99)'
                       ELSE 'Premium ($40 and up)'
                   END AS price_tier,
                   COUNT(DISTINCT p.id) AS products,
                   SUM(oi.quantity) AS units_sold,
                   ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
            FROM order_items oi
            JOIN products p ON p.id = oi.product_id
            GROUP BY price_tier
            ORDER BY MIN(p.price)
            """,
        ),
        (
            re.compile(
                _PINNED_YEAR_ONLY + r".*(monthly )?new customers.*(by month|2024)",
                re.I,
            ),
            """
            SELECT strftime('%Y-%m', signup_date) AS month,
                   COUNT(*) AS new_customers
            FROM customers
            WHERE signup_date >= '2024-01-01' AND signup_date < '2025-01-01'
            GROUP BY month
            ORDER BY month
            """,
        ),
        # Unique (active) customers per month -- the "monthly active buyers"
        # metric: how many *distinct* customers placed at least one order in
        # each month, as opposed to the raw order count. COUNT(DISTINCT
        # customer_id) collapses a customer's multiple orders in a month down
        # to one, so a repeat buyer is counted once per month. It requires
        # a distinctness
        # word (unique/distinct/active) plus a customer/buyer word, so it does
        # not shadow the plain "how many customers" count or the "new
        # customers by month" signup rule above it (which counts signups, not
        # buyers).
        (
            re.compile(
                _PINNED_YEAR_ONLY
                + r".*(?:(unique|distinct|active)\s+(customers?|buyers?|shoppers?)"
                r".*(month|2024)|"
                r"monthly.*(unique|distinct|active)\s+(customers?|buyers?))",
                re.I,
            ),
            """
            SELECT strftime('%Y-%m', o.order_date) AS month,
                   COUNT(DISTINCT o.customer_id) AS unique_customers
            FROM orders o
            WHERE o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'
            GROUP BY month
            ORDER BY month
            """,
        ),
        # Revenue by the quarter a customer *signed up* -- an acquisition view,
        # as opposed to the "revenue by quarter" rule below, which buckets by
        # when the order happened. The two answer different questions: a 2023-Q1
        # signup still ordering in 2024 counts under 2023-Q1 here and under
        # 2024-Qn there.
        #
        # Two design choices a reader should be able to defend:
        #   * Revenue is rolled up to one row per customer first (a CTE), and
        #     only then grouped by signup quarter. Joining customers straight to
        #     order_items and counting rows would make `customers` an item
        #     count, not a customer count.
        #   * LEFT JOINs with COALESCE(..., 0) keep customers who never ordered.
        #     An inner join would silently drop them, which shrinks each
        #     quarter's `customers` and inflates `revenue_per_customer`: the
        #     metric would flatter exactly the quarters whose signups did not
        #     convert.
        # Registered ahead of "revenue by quarter" because that rule's
        # `(revenue|sales).*(by|per).*quarter` would otherwise take
        # "revenue by signup quarter" and answer with order-date quarters.
        # The word "cohort" is deliberately not a trigger: the cohort-retention
        # rule owns it.
        (
            re.compile(
                r"\bsign[-\s]?up\s+quarters?\b"
                r"|\bquarters?\s+(?:of|they)\s+(?:sign[-\s]?up|signed\s+up|joined)\b",
                re.I,
            ),
            """
            WITH customer_revenue AS (
                SELECT c.id AS customer_id,
                       strftime('%Y', c.signup_date) || '-Q' || (
                           (CAST(strftime('%m', c.signup_date) AS INTEGER) + 2) / 3
                       ) AS signup_quarter,
                       COALESCE(SUM(oi.quantity * oi.unit_price), 0) AS revenue
                FROM customers c
                LEFT JOIN orders o ON o.customer_id = c.id
                LEFT JOIN order_items oi ON oi.order_id = o.id
                GROUP BY c.id
            )
            SELECT signup_quarter,
                   COUNT(*) AS customers,
                   ROUND(SUM(revenue), 2) AS revenue,
                   ROUND(SUM(revenue) / COUNT(*), 2) AS revenue_per_customer
            FROM customer_revenue
            GROUP BY signup_quarter
            ORDER BY signup_quarter
            """,
        ),
        # Revenue bucketed by calendar quarter for 2024. SQLite has no
        # quarter function, so the quarter number is derived from the month
        # with integer arithmetic: (month + 2) / 3 maps months 1-3 -> 1,
        # 4-6 -> 2, 7-9 -> 3, 10-12 -> 4. Kept with the other time-series
        # rules and ahead of the broad "total revenue" rule below so that
        # quarterly phrasings are not shadowed by it.
        (
            re.compile(
                _PINNED_YEAR_ONLY
                + _TOTALS_ONLY
                + r".*(?:(revenue|sales).*(by|per).*quarter|quarterly (revenue|sales))",
                re.I,
            ),
            """
            SELECT '2024-Q' || (
                       (CAST(strftime('%m', o.order_date) AS INTEGER) + 2) / 3
                   ) AS quarter,
                   ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
            FROM orders o
            JOIN order_items oi ON oi.order_id = o.id
            WHERE o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'
            GROUP BY quarter
            ORDER BY quarter
            """,
        ),
        # Customers who ordered in *every* quarter of 2024: the catalog's
        # only relational division (a "for all" query). Every other rule
        # asks "which rows satisfy X" -- an EXISTS-shaped question; this one
        # asks "which customers satisfy X for ALL members of a set" (all
        # four quarters), which no plain WHERE clause can express.
        #
        # The division is done as HAVING COUNT(DISTINCT quarter) = 4 rather
        # than the textbook double-NOT-EXISTS: one aggregate over a grouped
        # join reads as "covered 4 distinct quarters", while nested negated
        # quantifiers hide the same test inside two layers of negation. The
        # DISTINCT is load-bearing -- a customer with five orders all in Q1
        # has COUNT(*) = 5 but COUNT(DISTINCT quarter) = 1, and it is
        # quarters covered, not orders placed, that the question asks about.
        #
        # The 4 is hardcoded because it is a fact of the calendar, not of
        # the data: a year has four quarters whether or not anyone ordered
        # in all of them. Deriving the denominator from the data (COUNT of
        # quarters seen in orders) would quietly weaken the test in exactly
        # the case where it matters -- a dead quarter would shrink the
        # requirement to 3 and admit customers the question excludes.
        #
        # The quarter number reuses the (month + 2) / 3 integer-arithmetic
        # derivation from the revenue-by-quarter rule above, so the two
        # rules cannot disagree about which quarter a date belongs to.
        #
        # ORDER BY is readability only (name, with id as a deterministic
        # tiebreaker since the sample generator can produce duplicate
        # names); the answer is a *set* of customers, so the gold row is
        # marked "ordered": false.
        (
            re.compile(
                _PINNED_YEAR_ONLY + r".*(every|each|all\s+(four|4))\s+quarters?\b",
                re.I,
            ),
            """
            SELECT c.id AS customer_id,
                   c.name AS customer,
                   c.region,
                   COUNT(o.id) AS orders_2024
            FROM customers c
            JOIN orders o ON o.customer_id = c.id
            WHERE o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'
            GROUP BY c.id, c.name, c.region
            HAVING COUNT(DISTINCT
                       (CAST(strftime('%m', o.order_date) AS INTEGER) + 2) / 3
                   ) = 4
            ORDER BY c.name, c.id
            """,
        ),
        # First-half vs second-half 2024 revenue for every product: the
        # "what is trending up, what is trending down" question, which is
        # asked of products far more often than of the business as a whole.
        #
        # This is the catalog's only *conditional aggregation* (a pivot):
        # two date ranges become two side-by-side columns rather than two
        # rows, because SUM(CASE WHEN ... THEN ... ELSE 0 END) applies a
        # different filter per output column within one GROUP BY. The
        # alternative -- grouping by half and reading two rows per product,
        # or self-joining a filtered aggregate to itself -- makes the
        # subtraction that the question actually asks for (h2 - h1) awkward:
        # it cannot be expressed until the two halves sit in the same row.
        # This form scans the join once and lands both halves together.
        #
        # ELSE 0 rather than ELSE NULL is deliberate. A product sold in only
        # one half must report 0.00 for the other, not NULL: NULL would
        # propagate through the subtraction and drop exactly the products
        # whose change is most extreme -- the ones that appeared or vanished
        # -- from a result whose whole purpose is to surface them.
        #
        # pct_change divides by NULLIF(h1_revenue, 0) so a product with no
        # first-half sales yields NULL rather than a meaningless percentage
        # (SQLite returns NULL for x/0 rather than raising, so the guard is
        # about stating the intent, not about avoiding an error). Its
        # absolute change is still reported, which is the honest reading:
        # growth from zero has a magnitude but no percentage.
        #
        # The matcher owns the half/H1/H2 vocabulary, which no other rule
        # uses, and the ordering tiebreak on product name keeps two products
        # with an identical change in a stable order across runs.
        (
            re.compile(
                _PINNED_YEAR_ONLY
                + r".*(?:(first|1st|second|2nd)\s+half\s+of\s+(the\s+)?(year|2024)|"
                r"(first|1st)\s+half\b.*\b(second|2nd)\s+half\b|"
                r"\bh1\b.*\bh2\b|"
                r"half[-\s]?over[-\s]?half)",
                re.I,
            ),
            """
            WITH product_halves AS (
                SELECT p.name AS product,
                       SUM(CASE WHEN o.order_date < '2024-07-01'
                                THEN oi.quantity * oi.unit_price
                                ELSE 0 END) AS h1_revenue,
                       SUM(CASE WHEN o.order_date >= '2024-07-01'
                                THEN oi.quantity * oi.unit_price
                                ELSE 0 END) AS h2_revenue
                FROM products p
                JOIN order_items oi ON oi.product_id = p.id
                JOIN orders o ON o.id = oi.order_id
                WHERE o.order_date >= '2024-01-01'
                  AND o.order_date < '2025-01-01'
                GROUP BY p.id
            )
            SELECT product,
                   ROUND(h1_revenue, 2) AS h1_revenue,
                   ROUND(h2_revenue, 2) AS h2_revenue,
                   ROUND(h2_revenue - h1_revenue, 2) AS revenue_change,
                   ROUND(
                       100.0 * (h2_revenue - h1_revenue)
                       / NULLIF(h1_revenue, 0), 1
                   ) AS pct_change
            FROM product_halves
            ORDER BY revenue_change DESC, product
            """,
        ),
        # Busiest calendar days -- the ten dates with the most orders. This is
        # a *peak-day* question: it ranks individual dates, where the
        # day-of-week rule below pools every Monday into one row, and the
        # largest-orders rule ranks single orders by value, not days by volume.
        #
        # Revenue needs each order's total first, so the inner query totals
        # items per order and the outer one groups those orders by date.
        # Joining order_items straight to a GROUP BY order_date would make
        # COUNT(*) count line items rather than orders.
        #
        # RANK() (not ROW_NUMBER) is deliberate: the sample data has many
        # days tied on the same order count, and ROW_NUMBER would present an
        # arbitrary date-order tie-break as if it were a real ranking. With
        # RANK, tied days share a rank number and the reader can see it. The
        # LIMIT still cuts the list at ten rows, so the tail of a tie may be
        # truncated; the rank column makes that visible rather than hiding it.
        #
        # Two guards keep it from over-matching. The negative lookahead
        # declines "busiest day of the week" (a weekday question for the
        # rule below), and _UNSCOPED_ONLY declines period-scoped phrasings
        # ("busiest day in 2024") that this all-time SQL does not honour.
        (
            re.compile(
                _UNSCOPED_ONLY
                + r"(?!.*(?:\bof\s+(?:the\s+)?week\b|\bweekdays?\b)).*"
                r"(?:\b(?:busiest|peak|most[-\s]active)\s+(?:calendar\s+)?days?\b"
                r"|\bdays?\b[^?]*\bmost\s+orders\b"
                r"|\bmost\s+orders\b[^?]*\b(?:in|on)\s+a\s+(?:single\s+)?day\b)",
                re.I,
            ),
            """
            SELECT order_date AS order_date,
                   COUNT(*) AS orders,
                   ROUND(SUM(total), 2) AS revenue,
                   RANK() OVER (ORDER BY COUNT(*) DESC) AS busiest_rank
            FROM (
                SELECT o.id AS id,
                       o.order_date AS order_date,
                       SUM(oi.quantity * oi.unit_price) AS total
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.id, o.order_date
            )
            GROUP BY order_date
            ORDER BY orders DESC, order_date
            LIMIT 10
            """,
        ),
        # Order volume by month -- how many orders were placed in each calendar
        # month, with the revenue those orders brought in. The catalog already
        # had revenue by month (dollars) and monthly active customers (people);
        # this is the third monthly view, order *counts*, which is what an
        # operations question like "was March busier than February?" asks.
        #
        # Like the busiest-days rule, it totals items per order in a derived
        # table first and groups those orders by month afterwards. Joining
        # order_items straight to GROUP BY month would make COUNT(*) count
        # line items, not orders, and an order with three items would be
        # counted three times. The inner JOIN also means an order with no
        # items is not counted, so orders and revenue describe the same set.
        #
        # strftime('%Y-%m', ...) keeps the year in the label, so January 2024
        # and January 2025 stay separate rows rather than merging into one
        # "01" bucket. A month with no orders produces no row (there is no
        # calendar table to anchor a LEFT JOIN on); in the sample data every
        # month has orders, so this matters only if the data develops a gap.
        #
        # _UNSCOPED_ONLY declines period-scoped phrasings ("each month in
        # 2024", "last 6 months"): this SQL covers every month on record, and
        # answering a windowed question with all months would look right while
        # ignoring the window. "Revenue by month" is answered by an earlier
        # rule, so the "orders" noun is required here.
        (
            re.compile(
                _UNSCOPED_ONLY
                + r".*(?:\borders?\b[^?]*\b(?:by|per|each|every)\s+month\b"
                r"|\bmonthly\s+orders?\b"
                r"|\bmonth(?:ly)?\s+(?:order\s+)?(?:counts?|volumes?)\b"
                r"|\bnumber\s+of\s+orders\b[^?]*\bmonth\b)",
                re.I,
            ),
            """
            SELECT strftime('%Y-%m', order_date) AS month,
                   COUNT(*) AS orders,
                   ROUND(SUM(total), 2) AS revenue
            FROM (
                SELECT o.id AS id,
                       o.order_date AS order_date,
                       SUM(oi.quantity * oi.unit_price) AS total
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.id, o.order_date
            )
            GROUP BY month
            ORDER BY month
            """,
        ),
        # Revenue by calendar week -- the grain between the daily moving
        # average and the monthly totals. Weekly is the usual cadence for a
        # trading review, and it is the series the moving-average rule
        # explicitly declines ("a rolling average of weekly revenue"), so
        # without this rule every weekly phrasing fell through to a miss.
        #
        # Each order is labelled with the Monday that starts its week:
        # date(d, '-6 days', 'weekday 1') steps back six days, then forward
        # to the first Monday on or after that point, which is d itself when
        # d is a Monday and the previous Monday otherwise. A date label was
        # chosen over strftime('%W') (week-of-year number) because %W
        # restarts at every 1 January: a week that straddles New Year would
        # be split into two partial rows, and "week 00" of one year would
        # sort before "week 52" of the previous one only by accident of the
        # year prefix. A Monday date is one unambiguous, sortable key.
        #
        # Like orders-by-month, item totals are summed per order in a
        # derived table first, so COUNT(*) counts orders rather than line
        # items. A week with no orders produces no row (there is no calendar
        # table to anchor a LEFT JOIN on), and the first and last weeks on
        # record can be partial: on the sample data the final row covers a
        # single day. Both are visible in the output and noted in the README
        # rather than padded or trimmed.
        #
        # Guards: _UNSCOPED_ONLY, because the SQL covers every week on
        # record; a second dimension ("weekly revenue by region") is
        # declined because nothing here groups by it; and summaries or
        # transformations of the series ("average weekly revenue", "best
        # week", "week-over-week growth", "rolling ...") are declined because
        # each asks for a different result than the plain series. "Day of
        # week" phrasings never match: they need the word "weekly" or
        # "by/per/each week", and the day-of-week rule below owns them.
        (
            re.compile(
                _UNSCOPED_ONLY
                + r"(?!.*\b(?:regions?|categor(?:y|ies)|products?|customers?"
                r"|segments?|tiers?)\b)"
                r"(?!.*\b(?:average|avg|mean|median|growth|grow\w*|change[sd]?"
                r"|over|moving|rolling|trailing|cumulative|running|best|worst"
                r"|highest|lowest|top|most|least|peak|busiest)\b)"
                r".*(?:\bweekly\s+(?:revenue|sales|orders?|totals?)\b"
                r"|\b(?:revenue|sales|orders?)\b[^?]*\b(?:by|per|each|every)\s+week\b"
                r"|\bweek[-\s]by[-\s]week\s+(?:revenue|sales)\b)",
                re.I,
            ),
            """
            SELECT date(order_date, '-6 days', 'weekday 1') AS week_start,
                   COUNT(*) AS orders,
                   ROUND(SUM(total), 2) AS revenue
            FROM (
                SELECT o.id AS id,
                       o.order_date AS order_date,
                       SUM(oi.quantity * oi.unit_price) AS total
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.id, o.order_date
            )
            GROUP BY week_start
            ORDER BY week_start
            """,
        ),
        # Revenue split by day of the week (Sunday..Saturday). SQLite's
        # strftime('%w', ...) returns the weekday as a digit 0-6 with
        # Sunday == 0; a CASE expression turns that digit into a readable
        # name. Grouping and ordering use the numeric weekday (not the name)
        # so the rows come back in calendar order rather than alphabetically.
        # Kept with the other time-series rules and ahead of the broad
        # "total revenue" rule so day-of-week phrasings are not shadowed.
        (
            re.compile(
                r"(revenue|sales).*(day of (the )?week|day[- ]of[- ]week|"
                r"weekday|days? of the week)|by weekday",
                re.I,
            ),
            """
            SELECT CASE CAST(strftime('%w', o.order_date) AS INTEGER)
                       WHEN 0 THEN 'Sunday'
                       WHEN 1 THEN 'Monday'
                       WHEN 2 THEN 'Tuesday'
                       WHEN 3 THEN 'Wednesday'
                       WHEN 4 THEN 'Thursday'
                       WHEN 5 THEN 'Friday'
                       WHEN 6 THEN 'Saturday'
                   END AS weekday,
                   ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
            FROM orders o
            JOIN order_items oi ON oi.order_id = o.id
            GROUP BY CAST(strftime('%w', o.order_date) AS INTEGER)
            ORDER BY CAST(strftime('%w', o.order_date) AS INTEGER)
            """,
        ),
        # Average time between a customer's consecutive orders (purchase
        # cadence): a repeat-purchase engagement metric. The single CTE lines
        # every order up next to that same customer's previous order using
        # LAG(order_date) OVER (PARTITION BY customer_id ORDER BY order_date).
        # This is the only rule with a *partitioned* window: the earlier LAG
        # rule (month-over-month) has one unpartitioned series, whereas here
        # PARTITION BY restarts the LAG for each customer so gaps never span
        # two different customers. The order_date difference is taken in days
        # via julianday(), which converts an ISO date to a Julian day number
        # so the subtraction yields whole days. A customer's first order has
        # no prior order, so its LAG is NULL and gap_days is NULL; the outer
        # WHERE drops those rows, leaving one gap per repeat purchase, and AVG
        # is the mean of all such gaps. The ORDER BY breaks ties on o.id so
        # two orders a customer placed on the same day resolve identically on
        # every run (their gap is 0). The matcher owns the "time/days/gap
        # between orders" and "purchase/reorder cadence|frequency" phrasings,
        # none of which any other rule uses, so it neither shadows nor is
        # shadowed by the customer-lifespan or broad order-count rules.
        (
            # Guarded by _WHOLE_TABLE_ONLY: one mean gap across every repeat
            # purchase, so "which customer has the shortest time between
            # orders?" is declined. The alternation is wrapped so the
            # lookahead covers every alternative.
            re.compile(
                _WHOLE_TABLE_ONLY
                + r".*(?:(time|days?|gap|interval)\s+between\s+(orders|purchases)|"
                r"between\s+(consecutive\s+)?(orders|purchases)|"
                r"(order|purchase|reorder|repurchase)\s+"
                r"(cadence|frequency|interval)|"
                r"how\s+(often|frequently)\s+.*(order|purchase))",
                re.I,
            ),
            """
            WITH order_gaps AS (
                SELECT o.customer_id,
                       julianday(o.order_date) - julianday(
                           LAG(o.order_date) OVER (
                               PARTITION BY o.customer_id
                               ORDER BY o.order_date, o.id
                           )
                       ) AS gap_days
                FROM orders o
            )
            SELECT ROUND(AVG(gap_days), 1) AS avg_days_between_orders
            FROM order_gaps
            WHERE gap_days IS NOT NULL
            """,
        ),
        # Distribution of orders per customer: a purchase-frequency histogram
        # and the foundation of frequency-based (RFM) segmentation. This is a
        # *nested aggregation* -- the only rule that groups by the output of a
        # prior GROUP BY. The inner CTE collapses the orders table to one row
        # per customer carrying that customer's order count; the outer query
        # then groups those per-customer counts, so each result row reads
        # "this many customers placed exactly this many orders." Ordering by
        # order_count returns the histogram buckets low-to-high. It is a
        # distribution, not the single-number cadence metric owned by the
        # between-orders rule (which this does not use "frequency" wording to
        # avoid), and it is registered ahead of the broad order-count rule
        # below so "orders per customer" phrasings are not shadowed by it.
        (
            re.compile(
                r"distribution\s+of\s+(the\s+)?(number\s+of\s+)?orders|"
                r"orders?\s+per\s+customer|"
                r"(number|count)\s+of\s+orders\s+per\s+customer|"
                r"how\s+many\s+orders\s+(do|does)\s+(each|every|a)\s+customers?|"
                r"order[-\s]?count\s+(distribution|histogram|breakdown)|"
                r"(distribution|histogram|breakdown)\s+of\s+order\s+counts?",
                re.I,
            ),
            """
            WITH orders_per_customer AS (
                SELECT customer_id, COUNT(*) AS order_count
                FROM orders
                GROUP BY customer_id
            )
            SELECT order_count,
                   COUNT(*) AS customers
            FROM orders_per_customer
            GROUP BY order_count
            ORDER BY order_count
            """,
        ),
        # Multi-category orders: how many orders mix products from more
        # than one category, and what share of all orders that is. This is
        # a *basket-breadth* measure -- where basket size (units per order)
        # asks how much a customer buys at once, this asks how widely, which
        # is the quantity a cross-sell effort is trying to move.
        #
        # COUNT(DISTINCT p.category) is what makes the per-order count a
        # breadth: two Electronics items in one order are one category, not
        # two, so only genuinely mixed baskets clear the > 1 bar. The CTE
        # keeps "how many categories does each order touch" as its own
        # reusable per-order fact, and the *outer* WHERE applies the
        # more-than-one cut -- the filter belongs to this question, not to
        # the fact. The share's denominator is the orders table itself
        # rather than the CTE, so the reported percentage is honestly "of
        # all orders" even for a hypothetical order with no items (which
        # would be absent from the CTE).
        #
        # The natural phrasing contains "how many orders", which the broad
        # order-count rule below also matches; registering this rule ahead
        # of it is what routes the question here (first-rule-wins), and
        # `explain` reports the broad rule as shadowed for exactly this
        # question.
        # Guarded by _UNSCOPED_ONLY: the SQL has no date filter, so a
        # period-scoped phrasing ("... in 2023", "... this quarter") would
        # otherwise be answered with the all-time figure. See
        # :data:`_UNSCOPED_ONLY`.
        (
            re.compile(
                _UNSCOPED_ONLY
                + r".*(?:orders?\b.*\b(more than one|multiple|two or more|several)\b"
                r".*categor|cross[-\s]categor)",
                re.I,
            ),
            """
            WITH categories_per_order AS (
                SELECT oi.order_id,
                       COUNT(DISTINCT p.category) AS category_count
                FROM order_items oi
                JOIN products p ON p.id = oi.product_id
                GROUP BY oi.order_id
            )
            SELECT COUNT(*) AS multi_category_orders,
                   ROUND(
                       100.0 * COUNT(*) / (SELECT COUNT(*) FROM orders), 1
                   ) AS pct_of_orders
            FROM categories_per_order
            WHERE category_count > 1
            """,
        ),
        # The 10 largest orders by value -- the catalog's only *drill-down*:
        # every other rule aggregates away individual rows (by month, by
        # category, by customer), while this one surfaces specific orders,
        # with date and customer attached so an outlier can be followed up
        # ("who placed it, and when?"). That is the natural next question
        # after any aggregate looks off -- a spike in a monthly total is
        # usually one or two unusually large orders, and this is the query
        # that finds them.
        #
        # GROUP BY o.id is safe here even though order_date and the customer
        # name are selected bare: o.id is the orders table's primary key, so
        # both are single-valued within each group -- there is exactly one
        # date and one customer per order, so nothing is being arbitrarily
        # picked. Ordering is by the rounded alias (what the user sees) with
        # o.id as a deterministic tiebreaker, so two orders with equal totals
        # rank the same way on every run. The matcher owns the
        # largest/biggest/highest-value orders phrasings, which no other rule
        # uses; "top N orders" is claimed only with a following "orders" so
        # it cannot collide with the top-customers or top-products rules.
        (
            re.compile(
                r"(largest|biggest|highest[-\s]?value)\s+(\d+\s+)?orders?|"
                r"top\s+\d+\s+orders\b|"
                r"orders?\b.*\bhighest\s+(value|total)",
                re.I,
            ),
            """
            SELECT o.id AS order_id,
                   o.order_date,
                   c.name AS customer,
                   ROUND(SUM(oi.quantity * oi.unit_price), 2) AS order_total
            FROM orders o
            JOIN customers c ON c.id = o.customer_id
            JOIN order_items oi ON oi.order_id = o.id
            GROUP BY o.id
            ORDER BY order_total DESC, o.id
            LIMIT 10
            """,
        ),
        # The rules below are intentionally placed last. Matching is
        # first-rule-wins, so these broad aggregate phrasings ("how many
        # orders") do not shadow the more specific rules above (e.g. orders
        # in the last 30 days), which should take precedence.
        #
        # Each also carries the _UNSCOPED_ONLY and _UNGROUPED_ONLY guards:
        # being both last and broad is what makes them the catch-all that a
        # period-scoped or grouped question lands on, and every one of them
        # collapses a whole table to a single row with no date filter and no
        # GROUP BY. See those two constants for why declining beats
        # answering there. The revenue, order and product totals carry
        # _WHOLE_TABLE_ONLY too, for "which quarter had the highest total
        # sales?" and its kin, which name the grouping as their subject
        # instead of after a "by".
        # "Sales" is treated as a synonym for "revenue" here. Elsewhere in
        # the catalog the two already alternate freely ("revenue|sales"); this
        # rule was the exception, so "what are our total sales?" fell through
        # to no rule at all. Widening it is safe only because of the two
        # guards above it: "total sales by month in 2024" carries both a year
        # and a grouping word, so it is declined here and answered by the
        # dedicated monthly-sales rule registered much earlier.
        (
            re.compile(
                _UNSCOPED_ONLY
                + _UNGROUPED_ONLY
                + _WHOLE_TABLE_ONLY
                + r".*(?:(?:total|overall)\s+(?:revenue|sales)"
                + r"|how much\s+(?:revenue|sales))",
                re.I,
            ),
            """
            SELECT ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_revenue
            FROM order_items oi
            """,
        ),
        (
            re.compile(
                _UNSCOPED_ONLY
                + _UNGROUPED_ONLY
                + _WHOLE_TABLE_ONLY
                + r".*(?:how many orders|number of orders|total orders"
                r"|order count)",
                re.I,
            ),
            "SELECT COUNT(*) AS order_count FROM orders",
        ),
        # Catalog breadth by category: how many products each category carries
        # and the price range they span. This is the grouped counterpart to the
        # whole-catalog product count below, and it is registered ahead of it
        # for the same reason the customers-by-region rule sits ahead of the
        # customer count: the count rule's _UNGROUPED_ONLY guard already stops
        # it answering "how many products are in each category?" with one
        # number, so without this rule that question would get no answer.
        #
        # It reads `products` alone, so a category with no sales still appears
        # -- the point of a catalog-side question -- which a query joined
        # through order_items would silently drop. AVG(price) is the list
        # price in `products`, not a realised price: the sample data sells
        # every line at list, but the column a reader wants is the catalog's.
        #
        # ORDER BY breaks ties on category: the sample catalog is three
        # products in every category, so an exact four-way tie is the
        # ordinary case and would otherwise leave row order to SQLite's
        # grouping order and the eval's row-for-row comparison to luck.
        (
            re.compile(
                r"\b(?:how many|number of|count of)\s+products?\b[^?]*"
                r"\b(?:by|per|across|(?:in|for|within)\s+(?:each|every)|each)"
                r"\s+categor(?:y|ies)\b"
                r"|\bproducts?\s+(?:by|per)\s+categor(?:y|ies)\b"
                r"|\bproduct\s+counts?\b[^?]*\b(?:by|per)\s+categor(?:y|ies)\b"
                r"|\bwhich\s+categor(?:y|ies)\b[^?]*"
                r"\b(?:most|fewest|largest|smallest|highest|lowest)\s+"
                r"(?:number\s+of\s+)?products\b",
                re.I,
            ),
            """
            SELECT p.category AS category,
                   COUNT(*) AS product_count,
                   ROUND(AVG(p.price), 2) AS avg_price,
                   MIN(p.price) AS min_price,
                   MAX(p.price) AS max_price
            FROM products p
            GROUP BY p.category
            ORDER BY product_count DESC, category
            """,
        ),
        (
            re.compile(
                _UNSCOPED_ONLY
                + _UNGROUPED_ONLY
                + _WHOLE_TABLE_ONLY
                + r".*(?:how many products|number of products|product count"
                r"|products in (?:the )?catalog)",
                re.I,
            ),
            "SELECT COUNT(*) AS product_count FROM products",
        ),
    ]
