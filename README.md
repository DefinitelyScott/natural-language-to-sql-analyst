# nl2sql-analyst

A natural-language-to-SQL analytics assistant. Ask a question in plain English,
get back a SQL query, the results, and a short explanation — over a real SQLite
database. Ships with an **offline mode** so the whole project runs and is testable
without any API key, plus an optional LLM backend for open-ended questions.

This project was built to demonstrate three things together: relational data
modeling and SQL, clean Python packaging and testing, and practical LLM
engineering (prompting, guardrails, and evaluation).

## Why this exists

"Text-to-SQL" demos are easy to fake and hard to trust. The interesting part is
not generating *a* query — it's knowing whether the query is *correct*. So the
centerpiece here is an **evaluation harness** that runs generated SQL against a
gold query and compares the *result sets*, not the SQL strings. That is the
honest way to measure a text-to-SQL system.

## What's inside

```
nl2sql-analyst/
├── nl2sql/
│   ├── schema.py        # introspect the DB and render schema context for prompts
│   ├── llm.py           # LLM client (OpenAI-compatible) + offline rule-based fallback
│   ├── generator.py     # orchestrates NL question -> SQL
│   ├── runner.py        # read-only, guarded SQL execution
│   ├── output.py        # table / CSV / JSON / Markdown result formatters
│   ├── catalog.py       # pairs each offline rule with an example question
│   ├── cache.py         # on-disk reuse of SQL the LLM backend already wrote
│   ├── cli.py           # `nl2sql ask` / `explain` / `rules` / `schema`
│   └── api.py           # optional read-only HTTP front end (FastAPI)
├── scripts/build_sample_db.py   # generates a synthetic retail database
├── evals/
│   ├── gold.jsonl       # question / gold-SQL pairs (+ order-sensitivity flag)
│   ├── precision.jsonl  # questions the catalog must decline (over-match guard)
│   ├── paraphrases.jsonl # rephrasings that must route to the same rule
│   └── evaluate.py      # result-set comparison harness
├── docs/ARCHITECTURE.md # module boundaries, data flow, and design rationale
├── CONTRIBUTING.md      # how to add a question pattern, and the invariants to keep
└── tests/               # pytest suite (incl. test_docs.py, which checks the
                         # counts quoted below against evals/gold.jsonl)
```

For *why* the pieces fit together the way they do — where the trust boundary
sits, why offline matching is first-rule-wins, why the repair budget is one —
see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). For the step-by-step of adding
a question pattern — where a rule has to sit, when it needs the unscoped-only
guard, what the gold row's `ordered` flag changes — see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Build the sample database (synthetic retail data)
python scripts/build_sample_db.py

# 2. Ask a question (offline mode — no API key needed)
python -m nl2sql.cli ask "What were total sales by month in 2024?"

# 3. Run the evaluation harness
python evals/evaluate.py
```

Example output:

```
Question: What were total sales by month in 2024?

SQL:
  SELECT strftime('%Y-%m', o.order_date) AS month,
         ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
  FROM orders o
  JOIN order_items oi ON oi.order_id = o.id
  WHERE o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'
  GROUP BY month
  ORDER BY month;

Results (12 rows):
  month    revenue
  2024-01  18432.55
  2024-02  17790.12
  ...
```

## Offline mode vs. LLM mode

`nl2sql` resolves a question to SQL in two ways:

1. **Offline (default).** A rule-based matcher over a fixed catalog of
   analytical question patterns (listed below). Deterministic, free, and used by
   the test suite and CI, which keeps the repo runnable and verifiable by anyone
   who clones it.
2. **LLM.** If `OPENAI_API_KEY` is set and you pass `--llm`, the question and the
   rendered schema are sent to an OpenAI-compatible chat model, which returns
   SQL. The generated SQL still passes through the same read-only guardrails,
   and if it fails to execute the model gets one chance to rewrite it — see
   [Repairing SQL that fails](#repairing-sql-that-fails).

```bash
export OPENAI_API_KEY=sk-...
python -m nl2sql.cli ask "Which 5 customers spent the most last year?" --llm
```

### Few-shot examples for the LLM prompt

LLM mode is zero-shot by default: the model gets the rendered schema and the
question, and nothing else. `--examples` points it at a JSONL file of solved
`{"question": ..., "sql": ...}` pairs, and the three nearest to your question
are included in the prompt as worked examples.

```bash
python -m nl2sql.cli ask "Revenue by category last quarter" --llm \
  --examples my_solved_queries.jsonl
```

Examples are picked **per question**, using the same content-word similarity
that powers the "Did you mean" suggestions, so a question about categories is
shown category queries rather than whatever sits at the top of the file. What
they buy you is the conventions the schema text cannot state — that revenue is
`quantity * unit_price` off `order_items`, that a month is
`strftime('%Y-%m', o.order_date)`, that totals are rounded to two places.

Two things are worth knowing before you use it:

- **Your question is never shown as its own example.** If the file contains the
  question you just asked, that row is dropped, so a pool cannot quietly turn a
  generation into a lookup.
- **Do not point `--examples` at `evals/gold.jsonl` and then score the LLM
  backend.** The self-exclusion above removes the exact row; it cannot remove
  the near-neighbour rows, and those are what make few-shot work. The score
  would go up and would mean nothing — it would be measuring recall of the
  examples, not text-to-SQL. The harness itself passes no pool, so a plain
  `python evals/evaluate.py --llm` is uncontaminated.

The SQL cache follows your examples: the pool is folded into the cache key, so
swapping example files regenerates the SQL instead of replaying an answer
written from different examples. A run with no `--examples` is keyed exactly as
it was before the flag existed, so nothing already cached is orphaned. The key
covers the pool you pass and the wording of the prompt, not the code that ranks
examples — retuning that ranking is a code change, and like any code change it
wants `--no-cache` or a deleted `data/sql_cache.json`.

### The offline question catalog

Matching is **first-rule-wins**, so specific patterns are registered ahead of
broad ones — "orders in the last 30 days" must not be swallowed by "how many
orders". The catalog currently covers:

**Counts and totals** — customer count, order count, product count, total
revenue, customer headcount by region, and order count by region.

That last one is the grouped counterpart of the first, and it exists because of
how the ungrouped rules fail. Each of the four totals collapses a whole table to
one row, and each is registered last and phrased broadly ("how many customers"),
which is exactly what made *"how many customers are in each region?"* fall
through to the customer counter and come back as the single number 120 — a
plausible, correctly labelled figure that silently dropped the grouping the
question was entirely about. So the four now carry a `_UNGROUPED_ONLY` guard, a
negative lookahead for breakdown phrasing ("by region", "per category", "in each
month") that is the sibling of the `_UNSCOPED_ONLY` period guard beside it: a
breakdown the catalog cannot compute is declined and gets the CLI's nearest-
question suggestions, rather than answered with a total. Groupings the catalog
*does* implement are untouched, because their rules are registered earlier and
first-match resolution reaches them first. The region headcount is the one
grouping of a count the catalog implements, so it is registered immediately
ahead of the customer counter — adjacent on purpose, since the guard on one and
the existence of the other are a single decision. It carries each region's share
of the customer base beside the count, because a headcount split four ways is
read as a distribution and the alternative is doing that division by eye.
Order counts have the same shape: orders by customer region is answered (join
`orders` to `customers`, `COUNT(*)` so line items do not inflate the count, with
each region's share of all orders), while `evals/precision.jsonl` pins the other
half of the fix: "how many orders were placed in each category?" and "how many
products are in each category?" are recorded as questions the catalog must
*decline*, because no rule counts by those groupings.

A third guard, `_DESCENDING_ONLY`, covers the same failure along the ranking
axis. The top-products rule matched `products?.*by revenue` and the
top-customers rule matched `customers?.*spent`, so "what are the bottom 5
products by revenue?" came back as the five *best* products and "which
customers spent the least?" as the five biggest spenders. Both leaderboards now
decline any question carrying an ascending-rank word (bottom, worst, least,
lowest, fewest, smallest, weakest). The low end of the product ranking gets its
own rule; the customer one has none yet, so it is declined, and
`precision.jsonl` records it, along with "at least $1,000 in sales" (a
threshold, not a ranking) and the bottom products *by units*.

The top-customers rule had a second way to over-answer through the same
`customers?.*spent` alternative: a *comparison*. "Which customers spent more
than the average customer?" and "which customers spent over $1000?" are
filters, and both came back as the five-row leaderboard. The rule now declines
any question carrying a threshold word (average, more than, less than, above,
below, over, under). The above-average filter has its own rule, registered
ahead of the leaderboard; below-average and fixed-amount thresholds have none,
so they are declined, and `precision.jsonl` records four such phrasings.

A fourth guard, `_WEEK_WINDOW_ONLY`, covers the window axis. The
moving-average rule's SQL is fixed at a 7-day frame over daily revenue, but its
matcher accepted any "moving average", so "show the 30-day moving average" and
"a 3-month rolling average" came back as the 7-day series. The rule now declines
any other window length, a coarser series ("monthly", "weekly revenue") and any
period scope, while "a rolling weekly average" and "the 1-week rolling average"
still reach it. `tests/test_moving_average_window.py` pins both sides, and
`precision.jsonl` records four declined phrasings.

A fifth guard, `_WHOLE_TABLE_ONLY`, covers a grouped question that carries no
grouping preposition. `_UNGROUPED_ONLY` recognises a breakdown by its "by",
"per" or "in each", but "which region has the highest average order value?"
names the grouping as its subject instead. It matched the average-order-value
rule on the words "average order value" and came back as the single all-orders
figure, which does not name a region at all. Eleven rules that return one figure
(average and median order value, items per order, revenue per customer,
customer lifespan, time between orders, the repeat-customer count and rate, and
the revenue, order and product totals) now decline a question that opens with
"which" or "what" followed by a grouping. It is a separate guard and not part
of `_UNGROUPED_ONLY`, because that guard also sits on rules that return a list
of customers, and "which customers placed the most orders?" is exactly what
those answer. `tests/test_whole_table_guard.py` runs every rule carrying the new
guard against the sample database and fails if one returns more than one row.
The same change adds `_UNGROUPED_ONLY` to the average-order-value, median and
items-per-order rules, which had only the period guard, so "average order value
by category" no longer returns the overall average. `precision.jsonl` records
twelve declined phrasings. The guard only declines: a comparison the catalog
could answer from an existing breakdown ("which region has the highest average
order value?" is the first row of the by-region table) is not yet routed there.

A sixth guard covers a question filtered to one value. No rule's SQL has a
`WHERE region = ...` or `WHERE category = ...`; every one aggregates over all
four regions and all four categories. "What is the total revenue in the West?"
still matched the total-revenue rule on the words "total revenue" and returned
the all-store figure, and "how many customers are in the North region?"
returned every customer. With " in the West region" appended, 67 of the 70 gold
questions matched a rule. This guard is not a per-rule prefix like the other
five. The reason applies to the whole catalog, so `nl2sql.rules.named_value`
checks the question once, in `OfflineBackend.matching_rule_indexes`, and a
question naming one of the eight values matches nothing. A prefix on every
pattern would also have put the value list into each pattern that `nl2sql rules`
prints and searches. The error says why the question was declined:

```
Error: Offline backend has no rule that filters on one region, and this question names 'West'. Every offline rule covers every region; ask for the breakdown instead, or set OPENAI_API_KEY and use --llm.
```

`tests/test_value_filter_guard.py` compares the value list with the sample
database, appends a region and a category to every gold question and asserts
each one declines, and fails if any rule's SQL ever contains one of the values
as a literal, which is the point where this has to become a per-rule guard.
`precision.jsonl` records six declined phrasings. Two limits: product and
customer names are not covered ("revenue for the Yoga Mat" still reaches the
unfiltered rule), and a value used as an ordinary word ("customers who work
from home") is declined along with the real filters.

The period guard was first applied only to the whole-table totals, but the same
failure reached further: the all-time leaderboards and breakdowns (top
customers, top products by revenue, best-selling product, average order value,
revenue by category, revenue by region) have no date filter either, so "which
customers spent the most in 2023?" came back as the all-time leaderboard with
the year silently dropped. Those six rules now carry `_UNSCOPED_ONLY` as well,
and `precision.jsonl` records one year- or window-scoped question for each. A
side effect is one fewer order-dependent gold question below: "average order
value by month in 2024" no longer also matches the plain average-order-value
rule, because that rule now declines any question naming a year.

The guard's list of period units ("last month", "past 7 days", "this quarter")
also names "weekend", because `weeks?\b` does not match a word that continues
past "week": "how many orders did we get this weekend?" slipped through it and
was answered with the all-time order count. Adding the unit makes every
unscoped rule decline "this weekend" and "last weekend" at once, instead of
each rule guarding the word separately.

The opposite failure lived in the ten time-series rules whose SQL is pinned to
calendar 2024 (monthly sales, month-over-month growth, cumulative revenue,
revenue by quarter, and so on). Their patterns accepted any year, so "show
revenue by quarter in 2023" came back as four rows labelled `2024-Q1` ..
`2024-Q4`: not a dropped period but a substituted one. Those rules now carry
`_PINNED_YEAR_ONLY`, which declines any other calendar year and any relative
window ("last 6 months", "this year"). A question naming no period still gets
2024, which the month and quarter labels in the result make visible; making
the year a parameter would be a feature, not a guard. `tests/test_pinned_year.py`
finds the pinned rules from their SQL rather than from a list, rewrites each
one's gold questions to ask about another period, and asserts they decline, so
a new pinned rule added without the guard fails there unedited.

The remaining unscoped rules are tracked by `tests/test_unscoped_period.py`,
which finds every rule whose SQL names no date column, appends "in 2023", "in
the last 90 days" and "this year" to its gold question, and runs the result
through the whole offline backend, so a guarded rule that declines only to fall
through to an unguarded one still fails. Rules not yet guarded sit in its
`KNOWN_PERIOD_GAPS` list as a ratchet: a new gap fails the test, and so does a
fixed one left on the list. The five order-level statistics (average order
value by region, median order value, items per order, the order-value
distribution, and multi-category orders) have since been guarded as a batch,
with one period-scoped question each in `precision.jsonl`.

A third axis is **cadence**. The month-over-month growth rule keys on "revenue
growth", which is how people ask about change at any interval and for any
slice, so "year-over-year revenue growth", "quarterly revenue growth" and
"revenue growth by region" all came back as the same twelve month-on-month
rows. Year-over-year is not even answerable here, because the orders cover a
single calendar year. The rule now carries `_MONTHLY_CHANGE_ONLY`, which
declines any non-monthly cadence ("YoY", "quarter over quarter", "weekly") and
any breakdown other than by month, and the per-category change rule declines
the same cadences. Declining exposed the next layer: those questions then fell
through to revenue by quarter, by region and by category, which return totals
with no comparison in them. Those three rules carry `_TOTALS_ONLY` and decline
"growth", "grew", "trend" or "change"; `precision.jsonl` records six such
phrasings.

**Group-by breakdowns** — revenue by category, by region, and by region ×
category; top products by revenue, and the bottom five — a `LEFT JOIN` from
`products` with `COALESCE(..., 0)`, because at the low end the product that
never sold is the most important row and an inner join would drop it;
best-selling product by units, overall, within each category and within each customer region (the region rule rolls units up through orders to the customer, since region lives on `customers`); each category's share of total revenue
(`SUM(...) OVER ()`), and each product's share of its *own* category's revenue
(`SUM(...) OVER (PARTITION BY category)`, so the shares sum to 100 within each
category; before this rule existed, "what share of its category's revenue does
each product account for?" was answered by the category-share rule with four
category rows and no products, and that rule now declines a question naming
products. It declines superlatives such as "which product has the largest
share", period-scoped phrasings and shares of units or customers. One phrasing
still misroutes: "top products by share of category revenue" reaches the
top-products-by-revenue rule, which ranks across categories rather than within
them); revenue by the quarter a customer *signed up* (an acquisition view, distinct from revenue by order-date quarter; `LEFT JOIN` keeps signups who never ordered); category breadth — how many distinct categories each customer has bought
from, as a distribution (customers and share of buyers at each breadth level), which cuts the same
purchase facts the other way round from penetration: on the sample data 92 of 115 buyers have bought
from all four categories, so the thin 1-3 tail is the cross-sell opportunity; category purchase penetration — the share of the buyer
base that bought from each category, which is the *reach* complement of that
revenue share and can disagree with it (a cheap add-on can touch nearly every
customer off a thin slice of revenue, and a big-ticket line can do the reverse).
The buyer set is de-duplicated on (category, customer) so a repeat buyer counts
once, and the denominator is the customers who placed any order rather than
`COUNT(*) FROM customers`, so never-buying customers do not dilute a reach
figure they cannot contribute to; the denominator is returned as its own column
so the percentage can be re-derived from what is printed. The revenue-share
rule declines any share whose denominator is named as people ("share of
customers", "percentage of buyers"), so "what share of customers bought from
each category" cannot be answered with revenue percentages whatever order the
two rules sit in.
Also here: the most frequent customers (ranked by order count rather than spend, cut at `RANK() <= 10` instead of `LIMIT 10` so every customer tied for tenth place is kept; registered ahead of the spend leaderboard, which used to answer "top customers by number of orders" with a spend ranking, and it declines "fewest", year-scoped and per-region phrasings); order volume by month (orders and revenue per calendar month, counting orders rather than line items by totalling items per order in a derived table first; it declines year- and window-scoped phrasings rather than answer them with every month on record); revenue by week (orders and revenue per calendar week, each week labelled by the Monday that starts it via `date(order_date, '-6 days', 'weekday 1')` rather than `strftime('%W')`, whose week number restarts every 1 January and would split a week that straddles New Year; a week with no orders has no row, and the first and last weeks can be partial, which on the sample data makes the final row a single day; it declines year-scoped, per-region and summary phrasings such as "average weekly revenue" or "best week"); the weekend-vs-weekday split (orders, share of orders, revenue and average order value for the two kinds of day, classified with `strftime('%w') IN (0, 6)` over per-order totals so orders rather than line items are counted and averaged; the share uses `SUM(COUNT(*)) OVER ()` so its denominator is the same orders the rows are drawn from; weekends are two days in seven, so a weekend share near 28.6% means the same daily rate on both kinds of day, and the columns are totals rather than per-day rates; it is registered ahead of the average-order-value rules as well as the day-of-week rule, because before it existed "orders on weekends vs weekdays" was answered with the bare order count, "revenue on weekends vs weekdays" with the seven day-of-week rows and "average order value on weekends" with the all-orders figure, each a plausible number that dropped the split; it declines "which weekend", a second dimension such as "weekend revenue by month", and period scopes. One gap is left open on purpose rather than papered over: "weekend revenue by region" is declined here and then answered by the revenue-by-region rule with every day included, because teaching each breakdown rule to refuse a weekend filter is a separate change); the busiest calendar days (the ten dates with the most orders, ranked with `RANK()` so tied days visibly share a rank instead of an arbitrary tie-break posing as a ranking; it declines "busiest day of the week" and year-scoped phrasings rather than answer them with all-time dates); units sold by category (volume rather than dollars: `SUM(quantity)` plus `COUNT(DISTINCT order_id)`, since counting rows would count line items as orders); the order-value distribution — a `CASE` ladder over each order's total (computed once in a CTE, since an order's value exists only as an aggregate), reporting orders, share of orders and revenue per band; categories whose revenue beats the mean (a scalar subquery
in `WHERE`); revenue by price tier — fixed-threshold `CASE` *banding* of a
continuous variable, the complement of the `NTILE` spend quartiles below: bands
have fixed, meaningful boundaries whose populations move with the data, while
quantiles have equal-count populations whose boundaries move. Tiers are assigned
from the catalog list price, not the transacted unit price, so a product cannot
straddle bands if a sale happened at a different price.
Products priced above the average for their own category is a catalog-only
question (it reads `products` and nothing else): each product is compared to the
mean of *its* category, a per-row threshold supplied by a grouped derived table
joined on category. A single global `AVG(price)` would answer a different
question and would flag every item in an expensive category. The test suite
checks this with a two-category fixture where the global and per-category means
disagree.
This group also holds the catalog's only *compound* `SELECT`: revenue by
category with a grand-total row appended. Every other rule returns rows from a
single query; this one `UNION ALL`s two result sets at different levels of
aggregation, because SQLite has neither `ROLLUP` nor `GROUPING SETS`. The total
is derived from the same CTE as the category rows rather than re-scanned from
`order_items`, so the report *foots* by construction — it is the sum of the rows
printed above it, not a second measurement that could disagree at the cent.
`ORDER BY (category = 'Total')` uses SQLite's 0/1 booleans to pin the total last
whatever the revenue ordering does, which matters because the total is by
construction the largest value in the column and `revenue DESC` alone would sort
it to the top.

**Time series** — total sales by month, revenue by quarter, revenue by day of
week, new customers by month, unique active customers per month, orders in the
last 30 days.

**Period-over-period comparison** — first-half vs second-half 2024 revenue for
every product, with the absolute and percentage change between them. This is the
catalog's only *conditional aggregation*: `SUM(CASE WHEN ... THEN ... ELSE 0 END)`
pivots two date ranges into side-by-side columns in a single pass, so the change
the question asks for can be subtracted within one row. `ELSE 0` (not `ELSE
NULL`) keeps a product sold in only one half in the result instead of letting
NULL propagate through the subtraction and drop exactly the products whose
change is most extreme; `NULLIF` guards the percentage against a product with no
first-half sales.

**Window functions** — month-over-month revenue growth (`LAG`); the same trend
broken out per product category (a `LAG` partitioned by category, so each
category is compared against its own previous month rather than across the
category boundary — the whole-business growth rule declines a breakdown and the
plain "revenue by category" rule declines "change", because either would
otherwise answer this two-dimension question by silently dropping one of the
dimensions and still returning a plausible-looking table); cumulative
running-total revenue by month (an explicit `ROWS BETWEEN UNBOUNDED PRECEDING
AND CURRENT ROW` frame); a 7-day moving average of daily revenue (a *bounded*
`ROWS BETWEEN 6 PRECEDING AND CURRENT ROW` frame over a gap-free calendar spine
— the catalog's only recursive CTE; without the spine's
zero-filled days, a rows-based frame would silently span more than a week
whenever a day had no orders); the top-spending customer within each region (a
partitioned greatest-N-per-group ranking via `ROW_NUMBER()`); customer spend
quartiles (`NTILE(4)`); and the average gap between a customer's consecutive
orders (a partitioned `LAG` over `order_date`).

**Per-order statistics** — average order value overall, by region, and as a
monthly trend; median order value (a `LIMIT`/`OFFSET` middle-row query, since
SQLite has no `MEDIAN` function); average units per order (basket size); and
multi-category orders — the count and share of orders mixing more than one
product category (basket *breadth*, the cross-sell measure basket size is not).
A CTE computes `COUNT(DISTINCT category)` per order so repeated products in one
category count once, and the share's denominator is the `orders` table itself so
the percentage stays "of all orders" rather than "of orders with items".
This group also holds the catalog's only *drill-down*: the 10 largest orders by
value, returned as individual orders with their date and customer attached.
Every other rule aggregates rows away; this one surfaces the specific outliers
an aggregate points at — a spike in a monthly total is usually one or two
unusually large orders, and this is the query that finds them.

**Customer behavior (RFM-style)** — top 5 customers by spend; above-average
spenders (every customer whose lifetime spend exceeds the mean, which is taken
over *paying* customers so the bar is the same figure the ARPU rule reports; a
CTE totals spend per customer and a scalar subquery over that CTE supplies the
mean, the customer-level twin of the above-average-categories rule; a filter
with no `LIMIT`, returning `customer_id` because names repeat and the margin
over the mean beside each total; it declines below-average, per-region,
count-or-share and period-scoped phrasings); repeat customers and their mirror image, one-time
(single-order) customers; the repeat customer rate (customers with a second
order as a share of customers who ordered at all, with both counts returned
beside the percentage so the base is visible; the denominator is buyers rather
than the customer table, the same population the ARPU and per-product repeat
rules use, because a customer who never ordered has had no chance to repeat;
registered ahead of the repeat-customer count, which now declines share
vocabulary, so "what percentage of customers are repeat customers?" is no
longer answered with a bare count);
average revenue per customer, overall and by customer region (the grouped
form is registered ahead of the global one so "ARPU by region" is not answered
with a single figure); average customer lifespan; at-risk (lapsed)
customers, whose most recent order predates a recency cutoff anchored to the
data's newest order; the new-vs-returning revenue split; the distribution of
orders per customer (a nested aggregation — a purchase-frequency histogram); and
market-basket affinity (the product pairs most often bought together, via a
self-join of `order_items`).
Also here: the customers who have **never** placed an order — the catalog's only
*anti-join*. Every other rule asks which rows satisfy a condition; this one asks
which rows have no match at all, and it is the acquisition-side complement of the
at-risk rule above. That rule joins customers to orders inline, deliberately —
"at-risk" implies a relationship that has since gone quiet — so a customer with
no orders whatsoever cannot appear in it, and before this pattern the catalog
could only count never-buyers in aggregate (the activation rate below) and never
name one. `NOT EXISTS` expresses the question directly and lets SQLite stop at a
customer's first order; the gold query uses the `LEFT JOIN ... WHERE IS NULL`
form instead, so the eval compares two independent formulations rather than
running one query twice.
The load-bearing column is `days_since_signup`. Five names under the heading
"never ordered" read as five lost customers, but a signup from last week has not
failed to convert — it has not had the chance. The span is measured to the newest
order in the data rather than `today()`, the same anchor the at-risk rule uses, so
the output is reproducible rather than drifting by a day every day. It also
carries the honest reading of this particular result: on the sample data all five
never-buyers signed up within 90 days of the last order, so not one of them has
been dormant long enough to even meet the at-risk rule's own threshold. The
matcher also takes the "no orders" phrasings ("customers with no orders",
"customers without any orders"), but only when nothing qualifies them: "no
orders" is ambiguous in a way "never" is not — none *ever*, or none *lately*? —
so that alternative declines any named window ("in the last 90 days" stays with
the at-risk rule; "in 2024" declines), a window bounded by a connective ("since
March", "within", "recently"), and any per-group breakdown. With no window
named, "no orders" can only mean none at all, which is what `NOT EXISTS`
computes. `tests/test_no_orders_phrasing.py` pins both sides.
Also here: the repeat purchase rate per product — of the customers who ever
bought a product, the share who came back and bought it again. This is the
product-level counterpart of the repeat-customer count, and it measures
something that count cannot: whether an *individual* product earns a second
purchase (a consumable) or is bought once and done (a durable). The modelling
decision that makes it a re-purchase measure rather than a basket-size one is
`COUNT(DISTINCT o.id)` — a repeat buyer bought the product on two separate
*orders*, so three units in one basket is still one purchase decision. The
denominator is each product's own buyer base, not the customer table, so the
rate is comparable across products with very different reach, and both counts
are returned beside the percentage so a rate computed off a thin buyer base is
visible rather than hidden. It is registered ahead of the broad repeat-customer
rule, which would otherwise answer "which products have the most repeat
customers?" with a single business-wide number that silently drops the product
dimension.
This group also holds the catalog's only *relational division* (a "for all"
query): the customers who ordered in every quarter of 2024. Every other rule
asks which rows satisfy a condition — an EXISTS-shaped question — but "in
*every* quarter" quantifies over a set, which no plain `WHERE` clause can
express. The division is written as `HAVING COUNT(DISTINCT quarter) = 4` rather
than the textbook double-`NOT EXISTS`: one aggregate reads as "covered four
distinct quarters" instead of burying the same test in two layers of negation.
The `DISTINCT` is load-bearing (five orders all in Q1 cover one quarter, not
five), and the 4 is deliberately a constant — it is a fact of the calendar, so
deriving it from the quarters present in the data would quietly weaken the test
in exactly the case where a quarter had no orders at all.

**Revenue concentration** — the Pareto ("80-20") view: customers are ranked by
lifetime revenue, split into five equal groups with `NTILE(5)`, and each quintile
reports its revenue, its share of total revenue, and the *cumulative* share
through that quintile. The cumulative column is what separates this from the
spend quartiles below — quartiles say how much a tier is worth, concentration
says how much of the whole it accounts for, which is the question a running share
answers and a per-bucket total does not. (On this synthetic dataset the curve is
shallow: the top quintile takes ~36% of revenue, not 80%. The sample data is
generated from a uniform draw, so it has no long tail to find.)

**Customer segmentation** — RFM scoring: every buying customer is scored 1–5 on
recency, frequency and monetary value with three `NTILE(5)` windows, and labelled
with the combined RFM cell. This is the pattern that *composes* the single-lens
rules above — at-risk is recency-only, spend quartiles are monetary-only — which
matters because a customer can be a heavy spender and still be lapsing. The
recency window sorts `DESC` while the other two sort `ASC`, so that 5 always
means "best"; inverting that is the classic RFM bug and it is invisible in the
output, so a test pins the sort direction of each window.

**Cohort analysis** — monthly cohort retention: customers are grouped into
acquisition cohorts by the month of their *first* order, and each cohort's
retention is reported per month offset (one row per grid cell). This is the only
pattern that measures behavior relative to each customer's own start date rather
than the calendar, so the month offset is computed as arithmetic on `YYYY-MM`
(year × 12 + month) rather than with `julianday()`, which measures days and would
drift across months of unequal length.

**Activation** — time to first order, by signup cohort: for each month of
signups, how many of those customers ever ordered (the activation rate) and how
long the ones who did took to get there. It is the only pattern anchored on
`customers.signup_date` as a per-customer clock rather than as a bucket to count
signups in, and the only one whose join has to be a `LEFT JOIN` — a customer who
never ordered is precisely the numerator's complement, and an inner join would
drop them and report 100% activation for every month.

**Peaks and troughs** — best and worst month by revenue, returned as one
two-row result ("highest" and "lowest") whichever end the question names, so a
"worst month" question can never be answered with the best one. It declines
rather than guesses when the question is scoped to a year, a category, a region
or a different measure (growth, average order value), because the SQL ranks
total revenue over every month on record and would otherwise ignore the scope.

Two reading caveats are inherent to the metric rather than to this
implementation, and both are why the report is split by cohort instead of
blended into one average. The newest cohorts are *censored*: they have had less
time to convert than older ones, so a declining activation rate down the last
rows is a property of the observation window. And a cohort that signed up before
the first order in the database carries the gap to that date inside its average,
which is why the 2023 cohorts show a far larger `avg_days_to_first_order` than
the 2024 ones. Both are visible per cohort and invisible in a single number.

**Acquisition mix** — which category each customer's *first* order came from,
reported as the share of the customer base each category brought in. Activation
above asks whether and how quickly a signup converts; this asks what they
converted *on*. Its shape is two stacked `ROW_NUMBER()` windows: one picks a
single first order per customer — over `(order_date, id)` rather than
`MIN(order_date)`, since two orders can share a date and `MIN` would then match
both and count that customer twice — and one keeps the highest-spending category
within that order.

That second window is an attribution choice, and the one thing worth defending
here: 78 of the 115 customers who have ordered in the sample data have a first
order spanning more than one category, so "the" acquiring category is not
something the data contains — it has to be defined. Attributing the customer to
the category they spent the most in treats the largest line as the reason for the
visit and partitions the base exactly once, so `customers_acquired` sums to the
number of customers who have ordered and `pct_of_customers` sums to 100. Counting
the customer once per category present in the order is equally defensible and
answers a slightly different question, but it produces a percentage column
summing to ~196% on this data, which reads as a bug in a report even when it is
not. The cost of the choice is that a narrowly-lost second category leaves no
trace; that is a basket question, and the market-basket pattern above already
covers what rides along in an order.

Every pattern in this catalog has a matching row in `evals/gold.jsonl`, so each
one is measured by the evaluation harness rather than merely asserted here.

First-rule-wins has one failure mode: a pattern registered behind a broader one
that also matches its questions can never win, so it becomes dead code that
still *looks* implemented. `tests/test_rule_catalog.py` guards the whole catalog
against that — it resolves every gold question and asserts the mapping from
questions to rules is one-to-one, so a rule that no question reaches (shadowed,
or missing a gold row) and a rule that two questions share both fail the suite.
`OfflineBackend.matching_rule_indexes()` makes this checkable by returning
*every* rule a question matches, not just the winning one; `to_sql` takes the
first entry of that same list, so the diagnostic and the router cannot drift.

### Listing the catalog from the command line

The prose above describes the catalog; `rules` prints it. Each row is a rule in
matching order, with an example question that actually routes to it:

```bash
python -m nl2sql.cli rules
python -m nl2sql.cli rules --search region
python -m nl2sql.cli rules --format json
```

```
4 offline rule(s), in matching order:

rule  example                                           pattern
8     Who is the top-spending customer in each region?  (top|best|highest)[-\s]*(spending|spender)?\s*custo...
14    Show revenue by region and category.              (revenue|sales).*(region.*categor|categor.*region)|...
21    What is the average order value by region?        (average|avg).*order value.*region
37    Show revenue by region                            (revenue|sales).*by region
```

(Patterns abbreviated here for width; the command prints them in full.)

This is the discoverability counterpart to `explain`: `explain` says how a
question you already have resolves, `rules` says which questions exist to ask.
The rule numbers are the same ones `explain` reports, so a dry run and the
listing can be read against each other.

The examples are not a second hand-maintained list — they are drawn from
`evals/gold.jsonl` and re-matched through the live router on every run, so a
rule is only ever shown with a question that currently reaches it. If a newly
added broad pattern starts shadowing an older rule, that rule loses its example
here (and prints `(no example)`) the moment it happens, rather than continuing
to advertise a question that now routes elsewhere. A rule with no example is
listed rather than hidden, for the same reason.

`rules` needs no database — it inspects the in-process rule catalog only. A
`--search` that matches nothing exits 1, following grep, so a script can gate on
whether the catalog covers a topic.

### When the catalog has no rule for your question

`ask` and `explain` do not just fail — they offer the nearest questions the
catalog *can* answer, on stderr:

```bash
python -m nl2sql.cli ask "revenue by store"
```

```
Error: Offline backend has no rule for this question. Set OPENAI_API_KEY and use --llm for open-ended questions.

Did you mean:
  Show revenue by category
  Show revenue by region
  What is the total revenue?

Run `nl2sql rules` to list every question the offline backend answers, or `nl2sql rules --search <text>` to filter it.
```

Candidates are ranked by how many content words they share with what you typed
(filler words like "how" and "the" are ignored), with a character-similarity
tiebreak. They come from the same live-matched pairing `rules` prints, so every
question offered is one the backend provably answers rather than one that would
fail the same way yours did.

A question sharing no content word with the catalog gets no suggestions — only
the pointer to `rules`. Padding the list to a fixed length would read as a guess
and cost you a check per entry:

```bash
python -m nl2sql.cli ask "what is the meaning of life?"
```

```
Error: Offline backend has no rule for this question. Set OPENAI_API_KEY and use --llm for open-ended questions.

Run `nl2sql rules` to list every question the offline backend answers, or `nl2sql rules --search <text>` to filter it.
```

## Exporting results

By default `ask` prints a human-readable table (previewing 20 rows for
readability). Pass `--format csv` or `--format json` for a machine-readable
form with no preview limit. In these modes only the data is written to stdout —
the generated SQL goes to stderr — so you can redirect straight to a file:

```bash
python -m nl2sql.cli ask "Show revenue by category" --format csv > revenue.csv
python -m nl2sql.cli ask "Show revenue by region" --format json > revenue.json
```

`--format markdown` writes a GitHub-flavored pipe table, ready to paste into a
pull request, an issue or a written report. Numeric columns are right-aligned;
a `|` inside a value is escaped so it cannot split a cell. It is a presentation
format rather than a lossless one (a newline inside a value becomes a space), so
use CSV or JSON for anything a program will read back:

```bash
python -m nl2sql.cli ask "Show revenue by category" --format markdown
```

Every format is still bounded by the `--max-rows` safety cap (default 1000).
A capped result is *flagged*, not silently shortened: `runner` fetches one row
past the cap purely to learn whether more existed, and the CLI writes a warning
to stderr (never to stdout, so a redirected export stays clean) naming the cap
and how to raise it. This matters most for exports — a partial CSV that looks
complete is worse than one that admits it is partial.

## Explaining a query before running it

`explain` is a dry run: it generates the SQL for a question and reports how that
SQL was produced, without executing anything.

```bash
python -m nl2sql.cli explain "What is the average order value by region?"
```

```
Question: What is the average order value by region?
Backend:  offline

Matched offline rule #30: \A(?!...).*(average|avg).*order value.*region
Also matched (shadowed, in catalog order):
  #31: \A(?!...).*(average|avg).*order value

SQL (not executed):
  SELECT c.region, ROUND(AVG(order_total), 2) AS avg_order_value FROM ( ... ) GROUP BY c.region ...

Safety: passes the read-only validator.
```

(Patterns and SQL abbreviated here for width; the command prints them in full.)
That shadowed line is the whole point of the command: the per-region rule and
the overall average both match this question, and only their registration order
decides whether the answer is four regional averages or one company-wide figure
that silently drops the grouping.

Two things it is good for:

- **Auditing catalog ordering.** Matching is first-rule-wins, so a rule that
  matches but is registered later is inert. `explain` names those shadowed rules
  explicitly, which is how you tell a deliberate ordering from an accidental one
  when adding a pattern. (`tests/test_rule_catalog.py` enforces the same
  property across the whole gold set; `explain` is the interactive view of it.)
- **Pre-flighting untrusted SQL.** With `--llm` the model's output is shown and
  run through the same read-only validator `ask` uses — but never executed. The
  command exits `1` when the SQL would be rejected, so it can gate a script the
  way a linter does.

## Inspecting the schema

`schema` prints the introspected schema exactly as it is rendered into the LLM
prompt — the same text the model sees. `--counts` adds per-table row counts,
which is handy for sanity-checking the sample data build:

```bash
python -m nl2sql.cli schema
python -m nl2sql.cli schema --counts
python -m nl2sql.cli schema --no-values   # structure only
```

Text columns holding at most **12 distinct values** are annotated with those
values:

```
TABLE customers (
  id INTEGER PRIMARY KEY,
  name TEXT,
  region TEXT,  -- one of: 'East', 'North', 'South', 'West'
  signup_date TEXT
)
```

Structure alone would tell a model that `region` exists and holds text, but not
that the four strings in it are capitalised compass points. Asked to filter on
one, a model has to guess the literal — `'north'`, `'Northern'`, a region that
is not in the data — and a wrong guess does not raise an error. It returns zero
rows, which reads like a real answer to a question with no matches. Neither the
read-only validator nor the repair loop catches that, because nothing failed;
listing the values is what prevents it.

The cap is what makes this safe to leave on. Columns above it — `signup_date`,
`order_date`, customer names — are free-form data, not categories, and are left
out: listing them would bloat every prompt and copy row data into it for no
gain. Keys are skipped by kind for the same reason. Pass `--no-values` (or
`schema_context(..., max_distinct=0)`) for structure only.

## Serving it over HTTP

The CLI answers one question per process, which is the right shape for a
terminal and the wrong one for a notebook, a dashboard, or a teammate without
the repo checked out. `nl2sql/api.py` serves the same operations over HTTP:

```bash
pip install -e ".[api]"
uvicorn nl2sql.api:app

curl 'localhost:8000/ask?q=Show+revenue+by+category'
curl 'localhost:8000/explain?q=How+many+customers+do+we+have%3F'
curl 'localhost:8000/rules?search=revenue'
curl localhost:8000/health
```

Four endpoints, all `GET`: every operation is a side-effect-free read, so `GET`
is the honest verb — cacheable, pasteable into a browser, and reachable with
nothing but `curl`. Interactive OpenAPI docs are generated at `/docs`.

```json
$ curl -s 'localhost:8000/ask?q=Show+revenue+by+category'
{
  "question": "Show revenue by category",
  "sql": "SELECT p.category, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue FROM products p JOIN order_items oi ON oi.product_id = p.id GROUP BY p.category ORDER BY revenue DESC",
  "columns": ["category", "revenue"],
  "rows": [
    ["Electronics", 67877.7],
    ["Office", 32890.29],
    ["Home", 31905.86],
    ["Fitness", 24184.46]
  ],
  "row_count": 4,
  "truncated": false
}
```

It is a thin layer — every endpoint calls the same `generator` and `catalog`
functions the CLI does, so the two front ends cannot drift apart and a new
question pattern reaches both without either being edited. Where they *do*
differ, it is because over HTTP the caller is no longer the operator:

| | CLI | HTTP |
|---|---|---|
| Database | `--db <path>` | fixed at startup (`NL2SQL_DB`); **not** a parameter |
| LLM backend | `--llm` | absent |
| Row cap | `--max-rows`, unbounded | `max_rows`, capped at 10,000 |
| Deadline | `--timeout-ms`, `0` disables | `timeout_ms`, capped at 30,000 ms, never disabled |

Each row is the same reasoning: a flag is safe when the person typing it owns
the machine and pays the bill. A `?db=` parameter would turn a read-only
analytics endpoint into an arbitrary-SQLite-file reader for anyone who can
reach the port; an `llm=true` would let an unauthenticated query string spend
the operator's money; and an uncapped row count or deadline is a denial of
service whether or not anyone meant it that way.

Failures are translated rather than leaked: **422** for a question no rule
answers — carrying the same "did you mean" suggestions the CLI prints, which is
also what tells it apart from FastAPI's own validation 422 — **504** for a
missed deadline, **503** when the sample database has not been built, and
**500** for SQL the project's own validator rejects, because that one is a
defect here rather than anything the caller did.

The API is an optional extra, not a dependency. The CLI, the library and the
eval harness still run on the standard library alone.

## Safety guardrails

Generated SQL is never trusted blindly. `runner.py` enforces:

- single-statement, `SELECT`-only execution (no `INSERT/UPDATE/DELETE/DDL`),
  checked at the string level first because a string check can say *why* it
  refused ("multiple statements are not allowed");
- an **engine-level authorizer** as a second, independent layer: SQLite
  consults a callback for every operation while compiling a statement, and
  anything outside a four-item read-only allowlist (`SELECT`, table/column
  reads, function calls, recursive CTEs) is denied. The string check is a
  denylist and a denylist only rejects what it thought to name — the
  authorizer inverts that, so a construct the regex never anticipated (e.g.
  an `ATTACH`, which would open other files on disk) is still refused;
- a connection opened in read-only mode;
- a row cap on returned results, reported via `QueryResult.truncated` so a
  capped result is never mistaken for a complete one;
- an **execution deadline** of **5000 ms** by default, enforced by a SQLite
  progress handler that checks the clock every thousand virtual-machine
  instructions and cancels the statement once the budget is spent.

The first two layers decide whether a query may run; neither bounds how long it
runs for. A read-only `SELECT` can still be ruinously expensive — an accidental
cross join is the usual way, and it is exactly the mistake a model writing SQL
from a schema makes — and without a deadline it would hold the process open
indefinitely. `--max-rows` does not help: it bounds how much comes back, not
how much work SQLite does to produce it.

```bash
python -m nl2sql.cli ask "Show revenue by category" --timeout-ms 250
python -m nl2sql.cli ask "Show revenue by category" --timeout-ms 0   # no deadline
```

A cancelled query raises `runner.QueryTimeoutError`, which deliberately sits
*outside* the `sqlite3.DatabaseError` hierarchy. That is what keeps it out of
the repair loop below: a repair is worth making when the engine names something
to fix, and a deadline names nothing — the query may be perfectly correct and
merely expensive, so a rewrite would be a guess costing another full timeout.

## Repairing SQL that fails

An LLM writing SQL from a schema gets things wrong in a specific, recognizable
way: a column that does not exist, a join on the wrong key, a function SQLite
does not have. The engine names the problem precisely when it refuses to
compile the query — so `answer_question` hands that error, and the query that
caused it, back to the backend for one rewrite:

```
question ──► SQL ──► run ──► result
               ▲       │
               │       ▼ (error)
               └── repair(sql, error)      at most once
```

Details that matter:

- **The rewrite is re-validated.** It goes back through the same validator,
  authorizer and read-only connection as the first attempt, so the loop can
  change *what* is run, never what is allowed to run. A repair that returns
  `DROP TABLE` is rejected exactly as the first attempt would have been.
- **One attempt, not "until it works."** The errors a repair actually fixes are
  shallow ones, and the model is told exactly what was wrong; if a second
  rewrite is needed, the cause is usually a misreading of the schema that more
  retries will not resolve. A fixed budget also keeps the worst case of one
  question bounded and obvious — at most two model calls.
- **Guardrail rejections are repairable too.** A model that emitted two
  statements has made an ordinary mistake and can be told so; since the rewrite
  is re-validated, nothing rejected on the first pass can slip through on the
  second.
- **A repair is disclosed, not hidden.** Each failed attempt is recorded on
  `Answer.repairs` and reported on stderr by `ask`, because a result that
  needed a retry is a weaker signal than one that ran first time.
- **The offline backend opts out.** Repairing is an optional protocol
  (`llm.RepairingBackend`); offline SQL is hand-written and keyed to a fixed
  rule, so re-asking would return the same string. When the budget is exhausted
  — or the backend cannot repair at all — the failure surfaces as a
  `QueryFailedError` listing every attempt, rather than a raw SQLite traceback.

`tests/test_repair.py` drives the loop with scripted stub backends, so the
retry, the budget and the guardrail-on-rewrite property are all covered offline,
with no API key.

## Caching generated SQL

At `temperature=0`, asking a model the same question against the same schema
returns the same query — so `ask --llm` and `explain --llm` write what they
generate to `data/sql_cache.json` and replay it next time. Repeating a question
then costs nothing and returns instantly, and iterating on a rule or a report
stops being metered by the API.

```bash
python -m nl2sql.cli ask "Which 5 customers spent the most?" --llm   # calls the model
python -m nl2sql.cli ask "Which 5 customers spent the most?" --llm   # replays, no call
python -m nl2sql.cli ask "Which 5 customers spent the most?" --llm --no-cache
```

A cache is only as good as its key, and this one covers **every input that
decides the answer**:

- **the question, verbatim** — not lowercased or whitespace-collapsed, because
  the model gets the exact string and normalizing would assert an equivalence
  the cache is in no position to verify;
- **the rendered schema**, so rebuilding the database makes answers written
  against the old shape unreachable rather than wrong;
- **the model name**, so switching models does not replay the old one;
- **a fingerprint of the system prompt**, so editing the prompt invalidates
  everything written under it. This is the one people forget, and it is the one
  that bites: a cache blind to the prompt hides the exact change you edited the
  prompt to see.

Some deliberate limits:

- **Only the SQL is cached, never the rows.** The data can change under a
  cached query; the query text the model writes for fixed inputs cannot.
- **Repairs are not cached.** A repair is keyed on the SQL that failed and the
  error it raised, which only exist after an execution.
- **Failures are not cached.** A generation that raises is retried for real
  next time, not replayed as a permanent failure.
- **The offline backend is never cached.** It resolves a question with a regex
  scan, so a cache would only add a file read to the cheapest path there is.
- **The eval harness does not use the cache.** Scoring replayed answers would
  measure the cache, not the backend.
- **A cached answer is disclosed, not hidden.** `ask` notes the replay on
  stderr and `explain` prints a `Source: local cache` line, for the same reason
  a repair is reported: you should never mistake a reproduction for a fresh run.

The cache file is plain JSON, capped at 500 entries, gitignored, and safe to
delete at any time. A corrupt or unreadable one reads as a miss and is rewritten
on the next successful generation — an optimization must never be able to break
an answer.

## Evaluating quality

`evals/evaluate.py` loads `gold.jsonl`, generates SQL for each question, executes
both the generated and gold queries, and compares the resulting tables. It
reports execution accuracy (fraction of questions whose generated result set
matches the gold result set).

```
$ python evals/evaluate.py
Evaluated 74 questions  |  execution accuracy: 74/74 (100%)  [offline backend]
```

Run it against the LLM backend with `--llm` to benchmark a model.

The harness executes generated SQL directly and does **not** run the repair
loop, so what it reports is first-attempt accuracy. That is the number worth
tracking when comparing prompts or models — folding in a retry would let a
weaker first attempt hide behind a second one — but it means the figure
understates what `ask --llm` recovers from in practice.

### Per-question results

A single accuracy number tells you *that* a backend regressed, not *why*. Every
question therefore produces a structured record — the SQL that was generated,
whether the run errored or merely disagreed, the row counts on both sides, and
the first row where the two result sets diverge. Failures print that diagnostic
inline:

```
Failures:
  - What is the average order value?  [mismatch: first differing row (in sorted order, index 0): generated (612.44) vs gold (598.31)]
  - Show revenue by quarter in 2024.  [error: UnsafeQueryError: only SELECT/WITH queries are allowed]
```

A row-count difference is reported on its own, because when the two result sets
are different lengths the first positional disagreement is usually an artifact
of the misalignment rather than the real defect. The reported index is read
against the ordering the comparison actually used, which is why the message says
which one that was: order-sensitive questions are compared as returned, the rest
in sorted order.

`--json` writes the same records to a file, so a CI run can archive them and two
runs can be diffed:

```bash
python evals/evaluate.py --json eval-report.json
```

```json
{
  "backend": "offline",
  "total": 74,
  "passed": 74,
  "execution_accuracy": 1.0,
  "questions": [
    {
      "question": "What were total sales by month in 2024?",
      "ordered": true,
      "status": "pass",
      "gold_sql": "SELECT strftime('%Y-%m', o.order_date) AS month, ...",
      "generated_sql": "SELECT strftime('%Y-%m', o.order_date) AS month, ...",
      "generated_rows": 12,
      "gold_rows": 12,
      "detail": null
    }
  ]
}
```

`execution_accuracy` is a fraction rather than a rounded percentage so a machine
consumer keeps full precision; only the console line rounds.

### Comparing two runs

Accuracy alone cannot answer "did anything break". Two runs can post the same
number while failing a *different* set of questions — a regression and a fix
cancelling out — which is the normal case when benchmarking prompt or model
changes against the LLM backend, where accuracy is rarely 100%. `--compare`
diffs the current run against a report previously written by `--json` and
buckets every question by what changed:

```bash
python evals/evaluate.py --llm --json baseline.json   # record a baseline
# ...change the prompt or model...
python evals/evaluate.py --llm --compare baseline.json
```

The comparison block is printed after the usual run summary:

```
Comparison vs baseline  |  accuracy 89.5% -> 89.5%
  [REGRESSED] What is the best-selling product in each category?
  [fixed] What is the median order value?
```

Questions present in only one report are reported as `[new question]` or
`[dropped question]` rather than as a fix or a regression: a newly added gold
question that fails means the gold set grew to cover something the backend never
handled, not that something broke. Reports are keyed by question text, so a
report containing the same question twice is rejected rather than diffed
ambiguously.

The diff deliberately does not change the exit code. A regressed question is by
definition failing now, so it already makes the run exit non-zero; gating on it
a second time would add a condition that can never fire on its own. The
comparison's job is to say *which* questions moved.

### Paraphrase robustness

Execution accuracy has a blind spot the gold set cannot see past: it holds
exactly one phrasing per rule. A rule that matches only its own gold question
still scores 100%, and a newly added, broadly phrased rule inserted ahead of an
older one can quietly capture some of the older rule's phrasings without ever
touching the one phrasing the gold set uses.

`evals/paraphrases.jsonl` pins that down. Each record pairs a gold question with
an alternate phrasing and asserts the two route to the *same rule*:

```json
{"canonical": "Show revenue by category", "paraphrase": "Break down sales by category"}
```

Routing is compared, not the SQL. Two rules can emit identical SQL today and
diverge tomorrow, so equal SQL would let a paraphrase drift onto the wrong rule
unnoticed. Anchoring each canonical to a gold question is what makes routing
enough: the gold row already proves the rule they both reach returns the right
answer.

A record may instead carry a `known_gap` — a phrasing the catalog does *not*
reach today, with the reason:

```json
{"canonical": "What is the best-selling product in each category?", "paraphrase": "Within each category, which product sold the most units?",
 "known_gap": "the rule needs a top/best word adjacent to 'product'; 'sold the most units' carries the same meaning with none of that vocabulary"}
```

Known gaps are recorded rather than left out. A set assembled only from
phrasings that already work would measure nothing about the matcher's reach, and
would quietly reward narrowing a rule. They are reported but do not fail the
run, and they are excluded from the ratio's denominator, so documenting a gap
can never improve the headline. The set currently holds **116 gating pairs and
1 known gap**:

```
Paraphrase robustness: 116/116 rephrasings route to the canonical rule
  Known gaps (not gating): 1
```

Every rule the gold set reaches carries at least one rephrasing, and
`tests/test_paraphrase_guard.py` asserts it: a ratio is only as wide as the set
behind it, and an earlier version of this set covered 31 of the catalog's rules
while still printing 100%. Widening it to the whole catalog immediately found a
real defect — *"for every region, which customer spent the most?"* was falling
through to the global top-spenders rule, which answered it with one overall
ranking and silently dropped the per-region grouping.

The check gates the exit code for the same reason the precision guard does: a
paraphrase that drifts onto another rule still returns a well-formed, correctly
labelled table, so no accuracy number moves when it breaks. A known gap that
starts routing correctly is flagged as `[NOW ROUTING]` — the fix is to drop its
`known_gap` and let it join the gating set, so a later regression cannot undo it
silently. `tests/test_paraphrase_guard.py` fails on a stale one, and on the two
counts quoted above.

### Gold independence

Execution accuracy compares a generated query against a gold query, and that
comparison only carries information when the two were **written separately**. If
the gold SQL for a question is the offline rule's own SQL, the harness runs one
query twice and compares it to itself. The match is then guaranteed by
construction — it would still hold if the rule computed revenue by *region* for a
question asking about categories — so the row proves the SQL parses and executes,
and nothing about whether it answers what was asked.

That is not a hypothetical here. The harness measures it and prints it under the
other two checks:

```
Gold independence: 71/74 gold queries are written independently of the rule they test
  Self-comparing (not gating): 3 — these prove the SQL runs, not that it answers the question
    [COPY] rule #39: How many customers do we have?
    [COPY] rule #71: How many orders do we have?
    [COPY] rule #73: How many products are in the catalog?
```

So three rows of the 100% above are still self-referential, and the honest
reading of the headline is "74/74, of which 71 are real comparisons". Publishing
that number is the point: an eval set is a claim about a system, and a claim
nobody has audited for tautologies is worth less than a smaller one that has
been.

The fix is per-question — rewrite the gold query a different way that computes
the same answer (a different join order, a subquery where the rule uses a CTE, a
window function where the rule uses `ORDER BY ... LIMIT`) — so the backlog was
worked down rather than cleared at once. A rewrite only counts if it reaches the
answer by a different route: restating `COUNT(*) FROM products` as
`COUNT(DISTINCT id) FROM products` clears the text comparison without adding a
second opinion, which raises the ratio while proving nothing.

That is exactly what the three remaining rows are, and it is why this number
stops at 71/74 rather than climbing to 74/74. "How many rows are in this table"
has one honest formulation; the second one needed to clear the comparison would
be the same query wearing a different function name, and the two could not
disagree about a primary key however wrong the rule became. The backlog is at
its floor, not partway down it — so a future run whose count climbs above it would be
evidence of a metric being gamed, not of the eval set improving.

It is a **ratchet**, not a gate: `tests/test_gold_independence.py` records the 3
remaining copies by name and fails if a new one appears, so a pattern added with
copy-pasted gold SQL is caught immediately, while the irreducible rows stay
visible instead of turning every run red. It also fails if a rewritten query is
left on the list, so the list can only shrink. The harness measures and reports;
the test decides what is allowed to change.

Every rewritable row has now been rewritten, each taking a different route to
the same answer: per-order subtotals instead of one flat sum over the join
fan-out (monthly sales), a correlated subquery instead of `JOIN` plus `GROUP BY`
(top customers), aggregation before the customer join instead of after (largest
orders), `DISTINCT` in a subquery instead of `COUNT(DISTINCT ...)` (monthly
active customers), `julianday` arithmetic instead of a `date(..., '-30 day')`
string comparison (orders in the last 30 days), the join order reversed (revenue
by region and category), `substr` on the ISO date instead of `strftime('%Y-%m')`
(new customers by month), an explicit de-duplicating CTE instead of
`COUNT(DISTINCT order_id)` (products bought together), and a correlated
`ORDER BY ... LIMIT 1` instead of two stacked `ROW_NUMBER()` windows (first
category bought).

Each rewrite names, in `REWRITE_RATIONALE`, the specific way the rule could
break that the gold query would now catch — the claim "this is genuinely a
second opinion" is the one thing in the check a reader has to take on trust, so
it is written down per row rather than asserted once.

The two most recent both replace a hand-written `CASE` ladder with a *relation*,
which is the shape worth naming because a ladder is exactly where a silently
wrong label hides. Revenue by day of week: the rule reads the weekday from
`strftime('%w')` and names it with a seven-branch `CASE`, while the gold query
derives the weekday arithmetically from `julianday` and names it by joining a
`VALUES` list of the seven days — so the classic off-by-one in a `%w` mapping,
which still returns a full and plausible seven-row table, moves one side only.
Revenue by price tier: the rule bands prices with a `CASE` ladder and orders the
bands by the `MIN(p.price)` it observes in each, while the gold query states the
boundaries as data and assigns products by a half-open range join, ordering by
the declared lower bound. A misplaced comparison in the ladder therefore shifts
both the rule's tier assignment and its row order, and neither can follow it.

Because `gold.jsonl` cannot carry comments, the disagreement each rewrite is now
capable of producing is recorded in `REWRITE_RATIONALE` in
`tests/test_gold_independence.py`, and a test keeps that list from outliving the
rows it describes.

Two limits worth stating. The comparison normalizes whitespace, trailing
semicolons and case, and stops there — it is not a SQL parser, so a gold query
that is a copy with one column renamed reads as independent. The count is
therefore a **lower bound**: the true number of tautological rows can only be
higher than the one printed. And independence is a property of the *offline*
run only; under `--llm` the model writes its own SQL and cannot copy a gold query
it never saw, so the check is skipped rather than reported as vacuously perfect.

### Catalog shadowing

The offline backend routes by **first match** over an ordered list of regexes.
When a question matches one rule, order is irrelevant. When it matches several,
the answer is decided by which of them was registered first — and none of the
three checks above can see that. Execution accuracy compares the winner's output
against gold and never asks who else was in the running. The precision guard
only looks at questions that must match *nothing*. The paraphrase set only asks
whether two phrasings agree with each other, which they will whether or not a
third rule is one line away from taking both.

So the harness also reports, for every gold question, every rule it matches
rather than only the winner:

```
Catalog shadowing: 69/74 gold questions match exactly one rule
  Order-dependent (not gating): 5 — these reach the right rule only because it is registered first
    [SHADOWED] Show revenue by region and category.
        also matched by rule #28: Show revenue by category
        also matched by rule #53: Show revenue by region
    [SHADOWED] How much revenue comes from new vs returning customers?
        also matched by rule #51: How many repeat customers are there?
        also matched by rule #70: What is the total revenue?
```

Five of the seventy-four are decided this way, and **none of them is a bug**. In
every case the answering rule's pattern is strictly more demanding than the ones
behind it — "revenue by region *and category*" ahead of "revenue by category",
"revenue by category *with a total row*" ahead of "revenue by category" — which
is the ordering the catalog is supposed to have. Specific before general is the
reason first-match resolution works at all. Reporting them is not an admission;
it is the list of places where that discipline is load-bearing.

One is worth a closer look, because a mis-ordering there would not merely
coarsen the answer, it would change its subject:

- **"How much revenue comes from new vs returning customers?"** also matches the
  repeat-customer rule, which counts customers, and the total-revenue rule,
  which returns one grand total. The latter's unscoped/ungrouped guards do not
  decline this phrasing, because the split is expressed as "new vs returning"
  rather than as a year or a `by <dimension>` clause they know to look for.

A second entry of the same kind has been removed rather than accepted. "What
share of customers bought from each category?" used to match the
revenue-share-by-category rule as well as penetration: both return one
percentage per category and differ only in the denominator, so the wrong one
returns a table of the right shape with the wrong meaning. Order alone was what
kept it right, and it did not cover every phrasing: "what percentage of
customers *shop* in each category" used no purchase verb the penetration rule
knew, so it fell through and was answered with revenue shares. The revenue-share
pattern now declines any share whose denominator is named as people ("share of
customers", "percentage of buyers"), and penetration accepts that phrasing
directly, so the boundary lives in the patterns rather than in their order.

Two more left the list the same way. The global best-seller rule returns one
product for the whole catalog but carried no `by <dimension>` guard, so "best-
selling product in each category" and "... in each region" reached their own
rules only by being registered first. The real cost was in the groupings with
no rule at all: "best selling product by month" came back as one catalog-wide
product under a per-month label. The rule now carries the `_UNGROUPED_ONLY`
guard, so that question declines (a precision-guard row pins it) and the two
per-group gold questions no longer depend on catalog order.

The ARPU pair followed for the same reason. The ungrouped average-revenue-per-
customer rule could not carry `_UNGROUPED_ONLY`, because that guard reads "per
customer" as a breakdown and would decline the rule's own question. Without it,
"average revenue per customer by category" (or "... for each month", "... in
2023") came back as the single all-time, all-customer figure, and the per-region
gold question was safe only because its rule sat first. The rule now carries
`_UNSCOPED_ONLY` and `_UNGROUPED_EXCEPT_PER_CUSTOMER` (the grouping guard with
"per customer" exempted), and the revenue-by-category rule declines "per
customer", so those questions decline rather than land on a neighbouring rule
that returns totals; three precision-guard rows pin it.

"How has revenue by category changed month over month?" left the list as a side
effect of the cadence guards above: the whole-business growth rule now declines
"by category" and the revenue-by-category rule declines "changed", so the
per-category change rule is the only one that matches it.

Like gold independence this is a **ratchet, not a gate**.
`tests/test_shadowing.py` records the five by name — naming the losing rules by
*their* gold questions rather than by index, so inserting a rule does not
invalidate the record — and fails when the overlap set grows, including when a
question already on the list picks up a third claimant. The usual way that
happens is a pattern widened to catch a phrasing variant, which also widens it
across an older rule's question: nothing fails, the older question keeps working
only because of where the two happen to sit, and the dependency surfaces months
later when someone reorders the catalog for an unrelated reason. Each entry
carries a rationale saying what the rule behind it would have answered instead,
because "this overlap is correct ordering rather than a latent bug" is a
judgement, and an unexplained baseline is just a list of overlaps nobody has
looked at.

The check needs no database and no schema — shadowing is a property of the
patterns and their order — and it is offline-only, since an LLM has no rule
catalog to order.

### What counts as a matching result

Two details decide whether the reported accuracy is meaningful:

- **Column names are ignored.** A correct query may alias `revenue` as
  `total_revenue`; penalizing that would measure phrasing, not correctness.
- **Row order is checked only where it is part of the answer.** Each gold row
  carries an `ordered` flag. For a scalar aggregate ("how many customers do we
  have?") order is meaningless and rows are compared as a set. For a *ranking*
  ("the top 5 customers by spend") or a *sequence* ("revenue by month"), the
  right rows in the wrong order are a wrong answer, so those rows set
  `"ordered": true` and are compared as returned. 55 of the 74 gold questions
  are order-sensitive.

The flag is a judgment about the question, not a mechanical "does the gold SQL
have an `ORDER BY`" check — a gold query may sort purely so its output reads
nicely (one row per region, listed alphabetically) without the order carrying
any meaning. Those rows are deliberately left unordered.

Those counts are not maintained by hand. `tests/test_docs.py` parses them back
out of this README and compares them to `evals/gold.jsonl`, so adding a question
without refreshing the numbers fails the suite.

## Tests, linting and types

```bash
pytest -q
ruff check .   # same config CI runs, from pyproject.toml
mypy           # --strict over nl2sql/, evals/, scripts/; config in pyproject.toml
```

The whole suite runs with no API key, no network and without the `openai`
package installed — including the tests for the backend that uses all three.
`LLMBackend` reads `OPENAI_API_KEY` and lazily imports `openai` inside its
constructor, and `tests/test_llm_backend.py` installs a fake `openai` module in
`sys.modules` so that import resolves to a recorder. The alternative was to add
a `client` parameter to the constructor, which would put a seam in shipped code
that exists only for tests; the lazy import is already a seam.

That matters because the request itself is the thing worth pinning. Everything
that decides what the model is asked — which of the two system prompts is used,
`temperature=0`, the message order, whether few-shot examples are attached — is
assembled in `to_sql` and `repair`, and before those tests existed it was
asserted only by stubs that *stand in for* the class rather than exercise it. A
stub agreeing with itself proves nothing about the real request. None of this
claims the model writes good SQL; that is what `evals/` measures.

The shipped code type-checks clean under `mypy --strict`, enforced by CI as its
own job against the oldest supported interpreter. That is a gate rather than a
badge: turning it on surfaced a protocol (`llm.RepairingBackend`) that declared
only the method it adds and not the one every holder of it also calls, and a
sample-data builder that reused one variable name for two different row shapes.
`tests/` is excluded on purpose — a test double stubs most of the protocol it
stands in for, so strict annotations there would cost noise and buy nothing.

CI runs the lint as its own job alongside the test matrix. The ruff ruleset is
deliberately curated rather than `ALL` — each enabled family (pyflakes,
bugbear's `zip(strict=)` and mutable-default checks, unused-argument,
blind-except, private-member access) catches a class of defect this codebase
actively guards against, so any violation is signal. Tests are exempted from
the unused-argument and private-member rules: stubs implement a protocol's full
signature without consulting it, and reaching into internals is what a unit
test is for.

## License

MIT — see [LICENSE](LICENSE).
