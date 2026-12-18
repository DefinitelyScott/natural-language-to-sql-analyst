# Architecture

The README explains *what* this project does and how to run it. This document
explains *how it is put together and why* — the module boundaries, the path a
question takes through them, and the design decisions that are not obvious from
reading any single file.

`tests/test_architecture_doc.py` parses this file and checks its claims against
the code: every module has a section here, every symbol named here exists, and
the repair budget quoted below matches `nl2sql.generator.MAX_REPAIR_ATTEMPTS`.
A rename that this document does not follow fails the suite rather than quietly
turning into stale prose.

## The one-sentence shape

A question and a rendered schema go into a **backend**, which returns a SQL
string; that string is untrusted until a **validator plus a SQLite authorizer**
clear it; only then is it executed against a read-only connection, and the rows
come back to a formatter.

```
question ─┐
          ├─► generator ──► llm.Backend ──► SQL string ──► runner ──► QueryResult ──► output
schema ───┘   (orchestrates)  (offline rules            (validate +      (rows)      (table/
                               or LLM call)              authorize +                  csv/json)
                                                         read-only exec)
```

Two properties fall out of drawing the boundary there:

* **The backend has no authority.** It returns text. Everything that decides
  whether that text is allowed to touch the database lives in `runner`, on the
  other side of a function call the backend cannot influence. Swapping a
  deterministic rule matcher for a language model therefore changes what gets
  attempted, never what is permitted.
* **Generation is separable from execution.** Because SQL is an ordinary return
  value rather than something the backend runs itself, a dry run
  (`nl2sql explain`) is not a special mode — it is simply the same pipeline
  stopped one step early.

## Modules

### `nl2sql/schema.py`

Introspects the SQLite database and renders it as compact prompt context —
tables, columns with types, primary and foreign keys, and the distinct values of
columns that behave like categories.

The value hints exist because structure alone does not tell a model which
literals a `WHERE` clause has to match. A guessed category (`'north'` for
`'North'`) does not raise; it returns zero rows, and an empty result is the one
wrong answer neither the read-only validator nor the repair loop can see. Only
non-key text columns with at most `DEFAULT_MAX_DISTINCT` (12) short distinct
values are listed — above that a column is free-form data, and listing it would
copy rows into every prompt. The cap does the classifying, so no per-column
allowlist has to be kept in step with the schema.

The schema is rendered *once per question* and passed down as a plain string,
rather than each layer re-reading the database. That matters for the repair
loop: `nl2sql.generator.answer_question` hands the same schema text to the
retry that the failed query was written from, so a repair cannot be scored
against a schema the first attempt never saw.

### `nl2sql/llm.py`

Holds the `nl2sql.llm.Backend` protocol and its two implementations. It owns how
a question is *routed*; the catalog it routes against lives next door in
`nl2sql/rules.py`.

`nl2sql.llm.OfflineBackend` scans an ordered list of `(regex, SQL)` rules —
loaded once per instance via `nl2sql.rules.build_catalog` — and matches
**first-rule-wins**. That single choice drives most of the offline design:

* Ordering is semantic, not cosmetic. A narrow pattern must be registered ahead
  of a broad one — "orders in the last 30 days" would otherwise be swallowed by
  "how many orders" — so adding a rule can silently break an existing one.
* Because ordering can break things, it is made inspectable rather than trusted.
  `nl2sql.llm.OfflineBackend.matching_rule_indexes` returns *every* rule a
  question matches, not just the winner. `explain` prints the losers as
  "shadowed", and `tests/test_rule_catalog.py` asserts across the gold set that
  no rule is unreachable.
* `to_sql` routes through that same method instead of short-circuiting on the
  first hit, so the diagnostic and the behaviour cannot drift apart.
* One decline is decided before any rule is scanned. A question that names a
  single region or category ("revenue in the West") gets an empty match list,
  because no rule's SQL filters on a value and any match would answer for the
  whole table. `nl2sql.rules.named_value` holds the value list; the check sits
  in `matching_rule_indexes` so `explain`, the eval harness and `to_sql` all
  see the same decline.

`nl2sql.llm.LLMBackend` sends the schema and question to an OpenAI-compatible
chat model at temperature 0. It additionally implements
`nl2sql.llm.RepairingBackend`; `OfflineBackend` deliberately does not, because
its SQL is hand-written and keyed to a fixed rule — re-asking would return the
identical string, so a retry could only burn time. The distinction is a runtime
`isinstance` check against a `runtime_checkable` protocol, which keeps "can this
backend be repaired" a property of the backend rather than a flag the caller has
to remember to set.

`RepairingBackend` extends `nl2sql.llm.Backend` rather than standing beside it,
because repairing is a capability added to generating and never a substitute for
it: everything that holds one calls `to_sql` on it too. Declaring only `repair`
made `CachedBackend`'s own generation call untypeable, which is how the type
checker found it. The runtime check tightened with the annotation — `isinstance`
now requires both methods — so a class offering `repair` alone is refused where
it claims the capability instead of failing later with an `AttributeError`.

### `nl2sql/rules.py`

The offline catalog itself: every `(compiled regex, SQL)` pair the offline
backend can answer, in priority order, each with the reasoning for its SQL and
for its position in the list.

It is a separate module from `llm.py` on a data-versus-logic line. The matching
logic is about seventy lines; the table it consults is two thousand, most of
them comments justifying a particular window function or a particular `LEFT
JOIN`. Interleaved, the four methods that actually decide anything were unfindable
inside the table, and `OfflineBackend` read as though it were enormously more
complex than it is. Split, each file changes for one reason: adding a question
pattern touches only this module, and changing how questions are resolved touches
only `llm.py`.

`nl2sql.rules.build_catalog` is a function returning a fresh list rather than a
module-level constant, so no caller can mutate a list every backend instance
shares. Compiling the patterns is a per-instance cost measured in microseconds,
not a per-question one.

The two module-level lookahead guards live here rather than in `llm.py` because
only the rules use them. Each is a negative lookahead prepended to a catch-all
pattern: one keeps a period-scoped question ("revenue in 2023") away from the
rules that compute an all-time total, and the other keeps a grouped question
("revenue by region") away from the rules that return a single number. Both
exist so an unanswerable question raises `nl2sql.llm.NoRuleMatchError` and gets
the CLI's nearest-question suggestions, instead of returning a total wearing a
breakdown's label.

Ordering is load-bearing, not cosmetic, and the split preserves it exactly — see
the `llm.py` section above for why first-rule-wins makes position semantic, and
`tests/test_rule_catalog.py` for the assertion that no rule became unreachable.

### `nl2sql/cache.py`

Reuse of SQL the LLM backend has already written, so a repeated question costs
no model call. Two pieces: `nl2sql.cache.SqlCache`, a JSON file keyed by
`nl2sql.cache.cache_key` digests, and `nl2sql.cache.CachedBackend`, a wrapper
that consults it before delegating.

The design question that matters is *what belongs in the key*, and the answer is
everything that determines the value: the question verbatim, the rendered
schema, and — folded into one opaque `cache_identity` string the backend
supplies — the model name and a fingerprint of the system prompt. The prompt is
the component most easily forgotten and the most damaging to omit: a cache blind
to it replays yesterday's answer after the edit made to change that answer.

Two boundaries keep the wrapper from leaking into the rest of the pipeline:

* **Which backends can be cached is a capability, not a class check.**
  `nl2sql.cache.CacheableBackend` is a `runtime_checkable` protocol satisfied by
  anything that reports a `cache_identity`. `LLMBackend` does; `OfflineBackend`
  deliberately does not, so the default path — and therefore the whole test
  suite and CI — never touches a cache file.
* **A wrapper must not change what it wraps.** `CachedBackend` defines `repair`,
  so wrapping a backend that cannot repair would advertise a capability the
  delegate lacks and break `answer_question`'s protocol check from the inside.
  It refuses that at construction instead.

A hit and a miss are indistinguishable downstream — same SQL, same validator,
same execution — so `nl2sql.cache.CachedBackend.lookup` returns the hit flag
alongside the SQL and the CLI reports it, rather than any of the pipeline
branching on it. Reads and writes are best-effort throughout: an unreadable or
foreign-format file is a miss, an unwritable directory costs the caching and
nothing else. An optimization that can break an answer is not one.

### `nl2sql/generator.py`

Orchestration, and the only module that knows the full sequence.

Two entry points are kept separate on purpose:
`nl2sql.generator.answer_question` generates **and executes**;
`nl2sql.generator.explain_question` generates and inspects **without touching
the data**. Splitting them is what makes the dry run trustworthy — an
explanation has no code path that reaches `runner.run`, so pointing it at SQL
you do not yet trust is safe by construction rather than by discipline.

`answer_question` owns the repair loop, with a budget of **1 attempt**
(`nl2sql.generator.MAX_REPAIR_ATTEMPTS`). The repairs it fixes are shallow ones
— a hallucinated column, a function SQLite lacks — and the model is told exactly
what went wrong, so a second failure almost always means a misread schema that
more retries will not resolve. A small fixed budget also bounds the worst-case
cost of one question to two model calls and two executions, instead of leaving
latency and token spend open-ended.

Failed attempts are recorded on the `Answer` rather than discarded, and the CLI
reports them on stderr. An answer that needed a retry is weaker evidence than
one that ran first time, and hiding that would overstate how well the backend
performed.

### `nl2sql/runner.py`

The trust boundary. Generated SQL passes three independent layers:

1. `nl2sql.runner.validate` — a string-level check (single statement,
   SELECT/WITH only, denylisted write and DDL keywords). It runs first because
   it produces specific, actionable error messages.
2. A SQLite **authorizer** callback, consulted by the engine for every operation
   while a statement compiles, allowing only `SELECT`, `READ`, `FUNCTION` and
   `RECURSIVE`.
3. A wall-clock **deadline** (`nl2sql.runner.DEFAULT_TIMEOUT_MS`), armed by
   `nl2sql.runner._install_deadline` as a progress handler and reported as
   `nl2sql.runner.QueryTimeoutError`.

The two layers are not redundant, and the order is not arbitrary. A denylist can
only reject what someone thought to name; the authorizer inverts the question
and refuses anything not on a short allowlist, which covers constructs the regex
never anticipated. Running the readable check first means the common case — a
model that emitted two statements — produces a sentence a human can act on
rather than a generic `not authorized`. Opening the connection with `mode=ro`
protects the target file; only the authorizer covers the whole engine surface
(`ATTACH`, for instance, reaches *other files on disk*).

A string-level check has one failure mode the authorizer does not: it can refuse
a query that was never dangerous. `nl2sql.runner._scan` makes one left-to-right
pass over the SQL and returns it twice — once as written (comments removed) for
execution, once with everything inside quotes blanked for the checks to
read. Without that split the checks conflate data with syntax three ways:
`WHERE name = 'Create'` trips the keyword denylist, `'a; b'` reads as two
statements, and stripping comments before finding literals truncated
`SELECT 'x -- y'` to `SELECT 'x` — a syntax error in SQL the caller never wrote.
Quoted identifiers (`"..."`, and SQLite's `` `...` `` and `[...]` spellings) are
handled by the same rule. They were originally left out on the grounds that
nothing here generates them, which was true of the offline catalog and wrong
elsewhere: the LLM prompt asks for clear column aliases, so `AS "Last Update"` is
a query to expect, and a table named `"Order Details"` in a `--db` database cannot
be queried any other way. Blanking cannot weaken the boundary, because the
executed text is unchanged and SQLite never reads a quoted `DELETE` as a keyword.

The first two layers answer *may this run*; the third answers *for how long*.
They are different questions, and the first two cannot reach the second: a
cross join is read-only, single-statement, and touches nothing outside the
allowlist, yet would run until the process was killed. The deadline is a
progress handler rather than a watchdog thread because SQLite invokes it on the
calling thread between virtual-machine instructions — a cancellation point the
engine is already prepared for, with no concurrency to get wrong. The handler
sets its own flag before requesting the abort, so `run` can tell a deadline
apart from any other `OperationalError` without matching on message text.
`QueryTimeoutError` subclasses `RuntimeError`, not `sqlite3.DatabaseError`,
which is what keeps it out of the repair loop in `nl2sql.generator`.

`nl2sql.runner.run` fetches one row beyond `max_rows` purely as a probe: a
cursor gives no "there is more" signal, so a result that happens to be exactly
`max_rows` long is otherwise indistinguishable from one that was cut short. The
extra row is discarded and only its existence is reported, as
`QueryResult.truncated` — which is what lets an export warn instead of silently
dropping rows.

### `nl2sql/output.py`

Four pure formatters — `nl2sql.output.format_table`,
`nl2sql.output.format_csv`, `nl2sql.output.format_json`,
`nl2sql.output.format_markdown` — sharing a `(columns, rows)` signature so the
CLI can pick one by name.

The Markdown table decides each column's alignment from its values (right for
all-numeric, left otherwise) rather than from its name, and escapes `|` so a
value cannot split a cell. It is deliberately a presentation format: a newline
inside a value is collapsed to a space, which is fine for a table pasted into a
PR and wrong for data a program reads back — that is what CSV and JSON are for.

Only the table formatter takes a row limit. A terminal preview should stay
readable; an export should be complete, so the machine-readable formats apply no
limit of their own. They still cannot *promise* completeness, because
`runner.run` capped the rows before they ever arrived — hence the truncation
warning, which the CLI writes to stderr in every format so it can never land
inside a redirected CSV, JSON or Markdown file.

### `nl2sql/catalog.py`

Pairs each offline rule with an example question, for `nl2sql rules`.

The examples are read from the evaluation gold set rather than kept in a second
hand-maintained list, and the pairing is recomputed from the live matcher on
every call. So an example cannot go stale: if a newly added broad rule starts
shadowing an older one, the older rule loses its example immediately instead of
continuing to advertise a question that no longer reaches it. A rule with no
example is listed as `example=None` rather than dropped — an entry nothing
reaches is precisely the defect the catalog tests exist to catch, so hiding it
would hide the evidence.

The same pairing powers the "Did you mean" line `ask` and `explain` print when
no rule matches. `nl2sql.catalog.suggest_questions` ranks candidates by Jaccard
overlap of content words, with a `difflib` character ratio as tiebreaker only —
overlap is the readable signal (a suggestion is offered because it names the
same things), while raw string similarity would let a long candidate outrank a
short exact-topic match. Candidates are drawn through
`nl2sql.catalog.answerable_questions`, so every suggestion is one the live
matcher provably routes to a rule; suggesting a question that would fail the
same way the user's just did would be worse than suggesting nothing. When
nothing overlaps, nothing is offered — a list padded to a fixed length reads as
a guess and costs the reader a check per entry.

The scoring itself lives in `nl2sql/examples.py`, shared with the few-shot
selector.

### `nl2sql/examples.py`

Example questions: loading them, and ranking them against a question.

Two callers want the same operation. `nl2sql.catalog.suggest_questions` ranks
the offline catalog's examples to build the "Did you mean" line; the LLM backend
ranks a pool of solved `(question, sql)` pairs to pick the few-shot examples it
shows the model. `nl2sql.examples.similarity` is the one implementation, so a
phrasing the suggester treats as close is the same phrasing the prompt builder
treats as close.

Few-shot selection is **per question**, not a fixed header:
`nl2sql.examples.select_examples` returns the nearest
`nl2sql.examples.DEFAULT_LIMIT` pool entries, so a question about categories is
shown category queries. Examples communicate what the rendered schema cannot —
that revenue is `quantity * unit_price`, that a month is `strftime('%Y-%m', …)`
— which is why a pool is worth its tokens at all.

Two constraints shape the rest of the module:

* **The asked question is excluded from its own prompt.** A pool that happens to
  contain the question would otherwise turn a generation into a lookup with
  nothing in the output to say so. This is a last-line defence, not a licence: a
  pool drawn from an evaluation gold set still leaks its *neighbours*, which is
  exactly what makes few-shot work and exactly what makes the resulting score
  meaningless. `evals/evaluate.py` therefore passes no pool, and the
  `--examples` help text says why.
* **The cache key covers the prompt's inputs, not the selection code.**
  `nl2sql.examples.pool_fingerprint` digests the pool's contents and the header
  that introduces them, and `nl2sql.llm.build_cache_identity` folds that in.
  Those are the two things that can change with no code change — a caller swaps
  files, or someone rewords the instruction — so a key blind to either would
  replay SQL written under a different prompt. What it does *not* cover is the
  selection code itself: retuning `nl2sql.examples.similarity` can change which
  examples an unchanged pool yields, and no runtime digest can see that. It is a
  code change, and it gets the remedy every code change gets — delete the cache
  file or pass `--no-cache`. Drawing that line explicitly is the point; the same
  limit applies to the system prompt's neighbours and is worth stating rather
  than papering over. The pool is sorted before hashing, because a reordered
  pool selects identically and hashing it differently would orphan entries that
  are still correct. With no pool the few-shot segment is omitted entirely, so
  `nl2sql.llm.build_user_message` and the cache identity are both byte-identical
  to what they were before this module existed.

### `nl2sql/cli.py`

Argument parsing and presentation only; it holds no analytical logic.

The consistent rule is that **stdout carries data and stderr carries
diagnostics**. The generated SQL, repair notices and truncation warnings all go
to stderr in `csv`/`json` mode, which is what makes
`nl2sql ask "…" --format csv > sales.csv` produce a clean file. Exit codes
follow the same intent: `explain` exits 1 on SQL the validator would reject and
`rules --search` exits 1 on no matches, so both can gate a shell script without
anyone parsing prose.

### `nl2sql/api.py`

A second presentation layer, over HTTP instead of a terminal. Optional: it is
the only module that imports a third-party package for the non-LLM path, so it
lives behind the `api` extra and nothing else imports it.

It is the same shape as `cli.py` — parse a request, call `generator`, render
the result — and it holds no analytical logic either. That symmetry is the
design: both front ends call the same functions, so the HTTP surface cannot
answer a question differently from the command line, and a new question pattern
reaches both without either being touched.

Where the two front ends diverge, they diverge because **the caller is no longer
the operator**, and each difference follows from that one fact:

* The database path is bound once by `nl2sql.api.create_app` (or `NL2SQL_DB`)
  and is not a request parameter. `ask --db` is fine when the person typing it
  owns the machine; a `?db=` would make the service an arbitrary-SQLite-file
  reader for anyone who can reach the port.
* There is no `llm` parameter. `--llm` spends the money of the person who typed
  it; over an unauthenticated HTTP endpoint it would spend the operator's, so
  the switch is absent rather than defaulted off.
* The row cap and the execution deadline are bounded above
  (`nl2sql.api.MAX_ROWS_LIMIT`, `nl2sql.api.TIMEOUT_LIMIT_MS`), and there is no
  "no deadline" option at all. The CLI lets both go as high as the user likes,
  because the cost lands on the user.

Failures are translated rather than passed through, and the mapping is the part
worth arguing with: a question no rule answers is **422** with the same
suggestions the CLI prints (well-formed request, unprocessable instructions —
and the body carries `suggestions`, which is what distinguishes it from
FastAPI's own validation 422 on the same endpoint); a missed deadline is **504**,
since the deadline is the service's own; a missing database file is **503** with
the build command in the message; and SQL that the project's own validator
rejects is **500**, because the caller did nothing wrong and can do nothing
about it.

## Evaluation

`evals/evaluate.py` is the part of the repo that makes any quality claim
checkable, and it is deliberately not a unit test.

It measures **execution accuracy**: generate SQL, run it, run the gold query,
and compare the *result sets*. String-matching SQL would penalise a correct
query written differently, which measures phrasing rather than correctness.
Column names are excluded from the comparison for the same reason — a correct
query may alias differently.

Comparison is order-insensitive by default, with each gold row carrying an
`ordered` flag. For a ranking ("top 5 customers") or a sequence ("revenue by
month") the row order *is* part of the answer, and comparing those
order-insensitively would over-credit the backend on exactly the questions where
ordering is the hard part.

Every question yields a record, not just a tally, because a bare accuracy number
tells you *that* something regressed and never *why*. `--json` archives those
records and `--compare` diffs a run against them: two runs can post identical
accuracy while failing a different set of questions, so a per-question diff is
the only way to see a regression and a fix cancelling each other out.

## Testing strategy

Tests are grouped by the invariant they defend, not by module:

* **Behaviour** — `test_offline_backend.py`, `test_runner.py`, `test_repair.py`,
  `test_output.py`, `test_schema.py`, `test_cli.py`, `test_explain.py`,
  `test_suggestions.py`.
* **Catalog invariants** — `test_rule_catalog.py` pins one gold question per
  rule and asserts no rule is unreachable or shadowed into inertness.
  `test_shadowing.py` covers the same overlap from the question's side: it
  records every gold question that more than one rule claims, so the places
  where an answer depends on catalog order are enumerated rather than
  discovered. The first asks whether a rule ever wins; the second asks which
  rules lost, and to whom.
* **Harness correctness** — `test_evaluate.py`, `test_report_comparison.py`,
  `test_eval_exit_codes.py`. The thing that grades the system needs grading too;
  a harness that scores a wrong answer as correct is worse than no harness, and
  one that prints a failure but exits 0 is a gate CI cannot see.
* **Documentation** — `test_docs.py` checks the figures quoted in the README
  against `evals/gold.jsonl`, and `test_architecture_doc.py` checks this file
  against the package. Prose that claims a number is a claim like any other, and
  a stale figure in a README reads as a metric measured once and never
  re-measured.

CI runs ruff and `mypy --strict` as separate jobs, then the suite on Python
3.10–3.12, then the evaluation harness — which exits non-zero unless every gold
question passes, no precision guard trips and every gating paraphrase pair
still routes to its canonical rule (`test_eval_exit_codes.py` drives each
branch), so a regression in generated SQL fails the build even when
every unit test still passes. The type job checks `nl2sql/`, `evals/` and
`scripts/` on the oldest supported interpreter and without the optional `openai`
extra installed, which is what pins the promise that the offline path carries no
LLM dependency. `tests/` is outside that scope by design: a test double stubs
most of the protocol it stands in for, and demanding full annotations there
would add noise to code whose contract is the assertion it makes.

## Deliberate non-goals

* **The offline backend is not a parser.** It is a fixed catalog of recognised
  question patterns, chosen so the repo is fully runnable and verifiable with no
  API key. Growing it into a general NL grammar would trade the property that
  makes it useful — you can read any rule and know exactly what it does — for
  coverage the LLM backend already provides.
* **No result cache.** `nl2sql/cache.py` caches generated SQL, and only for the
  LLM backend: every question still re-introspects the schema and re-executes
  the query against the live database, so a hit saves a model call and never a
  read. The offline backend reports no `cache_identity`, so the default path —
  which is what CI and the eval harness run — never opens a cache file at all.
  Keeping execution out of the cache is what preserves the property this
  non-goal is really about: an answer always reflects the database as it is now,
  and the pipeline stays reproducible from a clean clone.
* **No write path, ever.** Not "writes are discouraged" — the authorizer denies
  them at compile time, so there is no code path through this project that can
  modify the database.
